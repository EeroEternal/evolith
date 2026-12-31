from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evolith.core.envelope import EnvelopeFailureLog, EnvelopeGap
from evolith.core.stepping_stones import SteppingStonesArchive
from evolith.models import EvolutionPlane, LineageNode
from evolith.xengine.research import failure_lesson
from evolith.xengine.self_host_rollout import SelfHostRolloutReceipt
from evolith.xengine.self_host_traffic import WINDOW, RequestCost
from evolith.xengine.shadow_calibration import ProposerSessionAttestation
from evolith.xengine.task import CandidateStatus

_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("plane", "TEXT NOT NULL DEFAULT 'l2_scheduler'"),
    ("niche_key", "TEXT NOT NULL DEFAULT '(plane=auto,target=deepseek_v41)'"),
    ("changed_lines", "INTEGER NOT NULL DEFAULT 0"),
    ("changed_files", "TEXT NOT NULL DEFAULT '[]'"),
    ("hypothesis", "TEXT NOT NULL DEFAULT ''"),
    ("patch_summary", "TEXT NOT NULL DEFAULT ''"),
    ("metric_delta", "TEXT NOT NULL DEFAULT ''"),
    ("screen_gain", "REAL NOT NULL DEFAULT 0"),
    ("net_gate_ratio", "REAL NOT NULL DEFAULT 1"),
    ("stage", "TEXT NOT NULL DEFAULT 'propose'"),
    ("baseline_hash", "TEXT NOT NULL DEFAULT ''"),
    ("upstream_sha", "TEXT NOT NULL DEFAULT ''"),
    ("origin", "TEXT NOT NULL DEFAULT 'proposer'"),
    ("frozen_run_sha256", "TEXT NOT NULL DEFAULT ''"),
    ("gate_contract_sha256", "TEXT NOT NULL DEFAULT ''"),
    ("gpu_hours", "REAL NOT NULL DEFAULT 0"),
    ("repair_of", "TEXT NOT NULL DEFAULT ''"),
    ("composition_key", "TEXT NOT NULL DEFAULT ''"),
    ("primitive_id", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_backend", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_api_base", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_serving_engine", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_engine_sha", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_engine_image_digest", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_engine_instance_id", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_self_hosted_verified", "INTEGER NOT NULL DEFAULT 0"),
    ("proposer_completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("proposer_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("proposer_wall_s", "REAL NOT NULL DEFAULT 0"),
    ("proposer_decode_tok_s", "REAL"),
    ("proposer_ttft_ms", "REAL"),
    ("target_segment", "TEXT NOT NULL DEFAULT ''"),
    ("expected_cut_us", "REAL"),
    ("theoretical_floor_us", "REAL"),
)


def compute_patch_stack_hash(patches: list[bytes]) -> str:
    """Compute a deterministic SHA256 digest of the ordered accepted patch stack."""
    hasher = hashlib.sha256()
    for patch in patches:
        hasher.update(len(patch).to_bytes(8, "big"))
        hasher.update(patch)
    return hasher.hexdigest()


_NOISE_TAIL_TOKENS: tuple[str, ...] = (
    "{",
    "}",
    "[",
    "]",
    "},",
    "],",
)
_EXCEPTION_KEYWORDS: tuple[str, ...] = (
    "traceback (most recent call last)",
    "runtimeerror:",
    "typeerror:",
    "valueerror:",
    "assertionerror",
    "indexerror:",
    "keyerror:",
    "attributeerror:",
    "cuda error",
    "panicked at",
    "error[e",
    "error:",
)
_ROOT_CAUSE_KEYWORDS: tuple[str, ...] = (
    "exact_token_match_rate",
    "violated cross-mode invariance",
    "logit drift",
    "mismatch",
    "regressed",
    "leak",
    "failed",
)


def _is_noise_tail_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped in _NOISE_TAIL_TOKENS:
        return True
    if stripped.startswith("TRITON_RECOMPILATIONS=0"):
        return True
    lower = stripped.lower()
    if re.match(r'^"[^"\n]+"\s*:', stripped) and not any(
        kw in lower for kw in _EXCEPTION_KEYWORDS
    ):
        return True
    return False


def _summarize_failure_reason(raw: str, max_chars: int = 360) -> str:
    """
    Distills multi-kilobyte remote compiler/progress logs into a concise single-line
    root cause preserving diagnostic exception/assertion lines instead of trailing
    JSON braces or `TRITON_RECOMPILATIONS=0` teardown banners (full log stays in `failure.json`).
    """
    text = raw.strip()
    if not text:
        return "None"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 2 and len(text) <= max_chars:
        return " | ".join(lines)
    head = (
        lines[0].split(":", 1)[0].strip()
        if lines[0].startswith("Remote benchmark")
        else lines[0][:100]
    )
    body = lines[1:]
    diagnostic_hits: list[str] = []
    for kw_group in (_EXCEPTION_KEYWORDS, _ROOT_CAUSE_KEYWORDS):
        for line in reversed(body):
            if _is_noise_tail_line(line):
                continue
            lower = line.lower()
            if any(kw in lower for kw in kw_group) and line not in diagnostic_hits:
                diagnostic_hits.append(line)
            if len(diagnostic_hits) >= 2:
                break
        if diagnostic_hits:
            break

    if diagnostic_hits:
        tail = " ; ".join(reversed(diagnostic_hits))
    else:
        fallback_candidates: list[str] = []
        for line in reversed(body):
            if _is_noise_tail_line(line):
                continue
            if line not in fallback_candidates:
                fallback_candidates.append(line)
            if len(fallback_candidates) >= 3:
                break
        if fallback_candidates:
            tail = " ; ".join(reversed(fallback_candidates))
        else:
            tail = " ; ".join(body[-2:])
    combined = f"{head}: {tail}" if tail and tail != head else head
    return combined[:max_chars]


def read_research_history(db: sqlite3.Connection, scope: str, limit: int) -> list[dict]:
    rows = db.execute(
        """SELECT c.candidate_id, c.status, c.niche_key, f.plan,
            (SELECT detail FROM candidate_events e WHERE e.candidate_id=c.candidate_id
             AND event_type='public_screen' ORDER BY event_id DESC LIMIT 1) AS screen,
            (SELECT detail FROM candidate_events e WHERE e.candidate_id=c.candidate_id
             AND event_type='retry_condition' ORDER BY event_id DESC LIMIT 1) AS lesson
           FROM research_forecasts f JOIN candidates c USING(candidate_id)
           WHERE f.scope=? ORDER BY c.generation DESC,c.candidate_id DESC LIMIT ?""",
        (scope, limit),
    )
    result = []
    for row in rows:
        item = dict(row)
        item["plan"] = json.loads(item["plan"])
        item.update(json.loads(item.pop("screen") or "{}"))
        lesson = item.pop("lesson")
        if lesson and item["status"] != "accepted":
            item.update(json.loads(lesson))
        expected = item["plan"].get("expected_screen_gain")
        if expected is not None and item.get("screen_gain") is not None:
            item["error"] = item["screen_gain"] - expected
            aa = item["plan"].get("diagnostics", {}).get("aa")
            if aa:
                item["inside_aa_range"] = abs(item["screen_gain"]) <= aa["max_abs_gain"]
        result.append(item)
    return result


def is_evalith_origin(origin: object) -> bool:
    return str(origin or "").strip().casefold().startswith("evalith")


class XEngineArchive:
    """
    Persistent xengine candidate archive integrated directly with Evolith's
    SteppingStonesArchive (DGM / MAP-Elites + AIDE^2 16x 4-Tuple Lineage Memory).
    """

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.stepping_stones = SteppingStonesArchive(db_path=db_path)
        self.stepping_stones._conn.close()
        self.stepping_stones._conn = self._conn
        self.envelope_log = EnvelopeFailureLog(db_path, conn=self._conn)

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY,
                generation INTEGER NOT NULL,
                parent_id TEXT,
                patch BLOB NOT NULL,
                source_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                evidence_dir TEXT NOT NULL DEFAULT '',
                failure_reason TEXT NOT NULL DEFAULT '',
                geomean_gain REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        existing = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(candidates)").fetchall()
        }
        for col_name, col_ddl in _EXTRA_COLUMNS:
            if col_name not in existing:
                self._conn.execute(
                    f"ALTER TABLE candidates ADD COLUMN {col_name} {col_ddl}"
                )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidate_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                stage TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT '',
                detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS research_forecasts (
                candidate_id TEXT PRIMARY KEY, scope TEXT NOT NULL, plan TEXT NOT NULL
            )"""
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS forecast_scope ON research_forecasts(scope)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS event_lookup ON candidate_events(candidate_id,event_type,event_id)"
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS baseline_overrides (
                override_id INTEGER PRIMARY KEY AUTOINCREMENT,
                previous_sha TEXT NOT NULL DEFAULT '',
                new_sha TEXT NOT NULL,
                reason TEXT NOT NULL,
                active_gate_config TEXT NOT NULL,
                gate_contract_sha256 TEXT NOT NULL DEFAULT '',
                candidate_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incumbents (
                incumbent_id INTEGER PRIMARY KEY AUTOINCREMENT,
                upstream_sha TEXT NOT NULL DEFAULT '',
                patch_stack_hash TEXT NOT NULL,
                gate_contract_sha256 TEXT NOT NULL DEFAULT '',
                gate_contract_json TEXT NOT NULL DEFAULT '{}',
                parent_incumbent_id INTEGER,
                candidate_id TEXT NOT NULL DEFAULT '',
                event_kind TEXT NOT NULL,
                is_anchor INTEGER NOT NULL DEFAULT 0,
                verified_vs_previous INTEGER NOT NULL DEFAULT 1,
                geomean_gain_vs_previous REAL NOT NULL DEFAULT 0,
                verified_vs_anchor_gain REAL,
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_roi (
                item_kind TEXT NOT NULL,
                item_id TEXT NOT NULL,
                injected_count INTEGER NOT NULL DEFAULT 0,
                accepted_after_inject_count INTEGER NOT NULL DEFAULT 0,
                guard_block_count INTEGER NOT NULL DEFAULT 0,
                last_seen_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (item_kind, item_id)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS anchor_checks (
                check_id INTEGER PRIMARY KEY AUTOINCREMENT,
                incumbent_id INTEGER NOT NULL,
                anchor_incumbent_id INTEGER NOT NULL,
                measured_gain_vs_anchor REAL NOT NULL,
                passed INTEGER NOT NULL,
                detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS self_host_rollouts (
                rollout_id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT NOT NULL,
                branch_name TEXT NOT NULL DEFAULT '',
                target_commit_sha TEXT NOT NULL DEFAULT '',
                previous_commit_sha TEXT NOT NULL DEFAULT '',
                previous_api_base TEXT NOT NULL DEFAULT '',
                candidate_api_base TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                canary_parity_rate REAL,
                canary_speedup_ratio REAL,
                rollback_executed INTEGER NOT NULL DEFAULT 0,
                rollback_verified INTEGER NOT NULL DEFAULT 0,
                active_api_base TEXT NOT NULL DEFAULT '',
                active_commit_sha TEXT NOT NULL DEFAULT '',
                detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        rollout_cols = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(self_host_rollouts)").fetchall()
        }
        for col_name, col_ddl in (
            ("previous_api_base", "TEXT NOT NULL DEFAULT ''"),
            ("candidate_api_base", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col_name not in rollout_cols:
                self._conn.execute(
                    f"ALTER TABLE self_host_rollouts ADD COLUMN {col_name} {col_ddl}"
                )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS proposer_sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT NOT NULL DEFAULT '',
                generation INTEGER,
                role TEXT NOT NULL DEFAULT 'builder',
                outcome TEXT NOT NULL DEFAULT 'succeeded',
                proposer_backend TEXT NOT NULL DEFAULT '',
                api_base TEXT NOT NULL DEFAULT '',
                serving_engine TEXT NOT NULL DEFAULT '',
                engine_commit_sha TEXT NOT NULL DEFAULT '',
                engine_image_digest TEXT NOT NULL DEFAULT '',
                engine_instance_id TEXT NOT NULL DEFAULT '',
                endpoint_verified INTEGER NOT NULL DEFAULT 0,
                attestation_conflict INTEGER NOT NULL DEFAULT 0,
                attestation_error TEXT NOT NULL DEFAULT '',
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                propose_wall_s REAL NOT NULL DEFAULT 0,
                decode_tok_s REAL,
                ttft_ms REAL,
                error TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        if "traffic_scope" not in {
            row["name"] for row in self._conn.execute("PRAGMA table_info(proposer_sessions)")
        }:
            self._conn.execute(
                "ALTER TABLE proposer_sessions ADD COLUMN traffic_scope TEXT NOT NULL DEFAULT ''"
            )
        self._conn.commit()

    def _log_event(
        self,
        candidate_id: str,
        event_type: str,
        *,
        stage: str = "",
        status: str = "",
        detail: str = "",
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO candidate_events (candidate_id, event_type, stage, status, detail)
            VALUES (?, ?, ?, ?, ?)
            """,
            (candidate_id, event_type, stage, status, detail[:500]),
        )

    def record_event(
        self,
        candidate_id: str,
        event_type: str,
        *,
        stage: str = "",
        status: str = "",
        detail: str = "",
    ) -> None:
        """Append an immutable lineage event row (e.g. divide-and-conquer worker outcomes)."""
        self._log_event(
            candidate_id,
            event_type,
            stage=stage,
            status=status,
            detail=detail,
        )
        self._conn.commit()

    def list_events(self, candidate_id: str | None = None) -> list[dict[str, Any]]:
        if candidate_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM candidate_events WHERE candidate_id = ? ORDER BY event_id ASC",
                (candidate_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM candidate_events ORDER BY event_id ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def record_forecast(self, candidate_id: str, scope: str, plan: dict) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO research_forecasts(candidate_id,scope,plan) VALUES (?,?,?)",
                (candidate_id, scope, json.dumps(plan, allow_nan=False)),
            )

    def research_history(self, scope: str, limit: int = 32) -> list[dict]:
        return read_research_history(self._conn, scope, limit)

    def list_accepted_for_primitive(self, primitive_id: str) -> list[dict[str, Any]]:
        """Return cold-verified `ACCEPTED` candidates touching `primitive_id`, ordered by gain descending."""
        rows = self._conn.execute(
            """
            SELECT * FROM candidates
            WHERE primitive_id = ? AND status = ?
            ORDER BY geomean_gain DESC, generation DESC
            """,
            (primitive_id.strip(), CandidateStatus.ACCEPTED.value),
        ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> XEngineArchive:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register_attempt(
        self,
        candidate_id: str,
        generation: int,
        parent_id: str | None,
        evidence_dir: str = "",
        *,
        origin: str = "proposer",
        gate_contract_sha256: str = "",
    ) -> None:
        """Records a candidate slot immediately before running the proposer so failed proposals never leave unindexed ghost directories."""
        self._conn.execute(
            """
            INSERT OR IGNORE INTO candidates (
                candidate_id, generation, parent_id, patch, source_hash, status,
                evidence_dir, stage, origin, gate_contract_sha256
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'propose', ?, ?)
            """,
            (
                candidate_id,
                generation,
                parent_id,
                b"",
                "",
                CandidateStatus.PROPOSED.value,
                evidence_dir,
                origin,
                gate_contract_sha256,
            ),
        )
        self._log_event(
            candidate_id,
            "register_attempt",
            stage="propose",
            status=CandidateStatus.PROPOSED.value,
            detail=f"origin={origin}",
        )
        self._conn.commit()

    def start_candidate(
        self,
        candidate_id: str,
        generation: int,
        parent_id: str | None,
        patch: bytes,
        source_hash: str,
        *,
        plane: EvolutionPlane = EvolutionPlane.L2_SCHEDULER,
        niche_key: str = "(plane=auto,target=deepseek_v41)",
        changed_lines: int = 0,
        changed_files: tuple[str, ...] | list[str] = (),
        hypothesis: str = "",
        patch_summary: str = "",
        evidence_dir: str = "",
        baseline_hash: str = "",
        upstream_sha: str = "",
        origin: str = "proposer",
        frozen_run_sha256: str = "",
        gate_contract_sha256: str = "",
        repair_of: str = "",
        composition_key: str = "",
        primitive_id: str = "",
        proposer_backend: str = "",
        proposer_attestation: ProposerSessionAttestation | None = None,
        target_segment: str = "",
        expected_cut_us: float | None = None,
        theoretical_floor_us: float | None = None,
    ) -> None:
        files_json = json.dumps(list(changed_files))
        eff_backend = proposer_backend or (
            proposer_attestation.proposer_backend if proposer_attestation is not None else ""
        )
        att_api_base = proposer_attestation.api_base if proposer_attestation is not None else ""
        att_engine = proposer_attestation.serving_engine if proposer_attestation is not None else ""
        att_sha = proposer_attestation.engine_commit_sha if proposer_attestation is not None else ""
        att_digest = (
            proposer_attestation.engine_image_digest if proposer_attestation is not None else ""
        )
        att_inst = (
            proposer_attestation.engine_instance_id if proposer_attestation is not None else ""
        )
        att_verified = (
            1
            if (proposer_attestation is not None and proposer_attestation.is_verified_self_hosted)
            else 0
        )
        att_comp_toks = (
            proposer_attestation.completion_tokens if proposer_attestation is not None else 0
        )
        att_prompt_toks = (
            proposer_attestation.prompt_tokens if proposer_attestation is not None else 0
        )
        att_wall_s = proposer_attestation.propose_wall_s if proposer_attestation is not None else 0.0
        att_tok_s = proposer_attestation.decode_tok_s if proposer_attestation is not None else None
        att_ttft_ms = proposer_attestation.ttft_ms if proposer_attestation is not None else None
        self._conn.execute(
            """
            INSERT INTO candidates (
                candidate_id, generation, parent_id, patch, source_hash, status,
                evidence_dir, plane, niche_key, changed_lines, changed_files,
                hypothesis, patch_summary, stage, baseline_hash, upstream_sha,
                origin, frozen_run_sha256, gate_contract_sha256, repair_of, composition_key, primitive_id,
                proposer_backend, proposer_api_base, proposer_serving_engine,
                proposer_engine_sha, proposer_engine_image_digest, proposer_engine_instance_id,
                proposer_self_hosted_verified, proposer_completion_tokens,
                proposer_prompt_tokens, proposer_wall_s, proposer_decode_tok_s,
                proposer_ttft_ms, target_segment, expected_cut_us, theoretical_floor_us
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'local', ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            ON CONFLICT(candidate_id) DO UPDATE SET
                patch = excluded.patch,
                source_hash = excluded.source_hash,
                status = excluded.status,
                evidence_dir = CASE WHEN excluded.evidence_dir != '' THEN excluded.evidence_dir ELSE candidates.evidence_dir END,
                plane = excluded.plane,
                niche_key = excluded.niche_key,
                changed_lines = excluded.changed_lines,
                changed_files = excluded.changed_files,
                hypothesis = excluded.hypothesis,
                patch_summary = excluded.patch_summary,
                stage = 'local',
                baseline_hash = CASE WHEN excluded.baseline_hash != '' THEN excluded.baseline_hash ELSE candidates.baseline_hash END,
                upstream_sha = CASE WHEN excluded.upstream_sha != '' THEN excluded.upstream_sha ELSE candidates.upstream_sha END,
                origin = CASE WHEN excluded.origin != '' THEN excluded.origin ELSE candidates.origin END,
                frozen_run_sha256 = CASE WHEN excluded.frozen_run_sha256 != '' THEN excluded.frozen_run_sha256 ELSE candidates.frozen_run_sha256 END,
                gate_contract_sha256 = CASE WHEN excluded.gate_contract_sha256 != '' THEN excluded.gate_contract_sha256 ELSE candidates.gate_contract_sha256 END,
                repair_of = CASE WHEN excluded.repair_of != '' THEN excluded.repair_of ELSE candidates.repair_of END,
                composition_key = CASE WHEN excluded.composition_key != '' THEN excluded.composition_key ELSE candidates.composition_key END,
                primitive_id = CASE WHEN excluded.primitive_id != '' THEN excluded.primitive_id ELSE candidates.primitive_id END,
                proposer_backend = CASE WHEN excluded.proposer_backend != '' THEN excluded.proposer_backend ELSE candidates.proposer_backend END,
                proposer_api_base = CASE WHEN excluded.proposer_api_base != '' THEN excluded.proposer_api_base ELSE candidates.proposer_api_base END,
                proposer_serving_engine = CASE WHEN excluded.proposer_serving_engine != '' THEN excluded.proposer_serving_engine ELSE candidates.proposer_serving_engine END,
                proposer_engine_sha = CASE WHEN excluded.proposer_engine_sha != '' THEN excluded.proposer_engine_sha ELSE candidates.proposer_engine_sha END,
                proposer_engine_image_digest = CASE WHEN excluded.proposer_engine_image_digest != '' THEN excluded.proposer_engine_image_digest ELSE candidates.proposer_engine_image_digest END,
                proposer_engine_instance_id = CASE WHEN excluded.proposer_engine_instance_id != '' THEN excluded.proposer_engine_instance_id ELSE candidates.proposer_engine_instance_id END,
                proposer_self_hosted_verified = CASE WHEN excluded.proposer_self_hosted_verified != 0 THEN excluded.proposer_self_hosted_verified ELSE candidates.proposer_self_hosted_verified END,
                proposer_completion_tokens = CASE WHEN excluded.proposer_completion_tokens > 0 THEN excluded.proposer_completion_tokens ELSE candidates.proposer_completion_tokens END,
                proposer_prompt_tokens = CASE WHEN excluded.proposer_prompt_tokens > 0 THEN excluded.proposer_prompt_tokens ELSE candidates.proposer_prompt_tokens END,
                proposer_wall_s = CASE WHEN excluded.proposer_wall_s > 0 THEN excluded.proposer_wall_s ELSE candidates.proposer_wall_s END,
                proposer_decode_tok_s = COALESCE(excluded.proposer_decode_tok_s, candidates.proposer_decode_tok_s),
                proposer_ttft_ms = COALESCE(excluded.proposer_ttft_ms, candidates.proposer_ttft_ms),
                target_segment = CASE WHEN excluded.target_segment != '' THEN excluded.target_segment ELSE candidates.target_segment END,
                expected_cut_us = COALESCE(excluded.expected_cut_us, candidates.expected_cut_us),
                theoretical_floor_us = COALESCE(excluded.theoretical_floor_us, candidates.theoretical_floor_us)
            """,
            (
                candidate_id,
                generation,
                parent_id,
                patch,
                source_hash,
                CandidateStatus.PROPOSED.value,
                evidence_dir,
                plane.value,
                niche_key,
                changed_lines,
                files_json,
                hypothesis,
                patch_summary,
                baseline_hash,
                upstream_sha,
                origin,
                frozen_run_sha256,
                gate_contract_sha256,
                repair_of,
                composition_key,
                primitive_id,
                eff_backend,
                att_api_base,
                att_engine,
                att_sha,
                att_digest,
                att_inst,
                att_verified,
                att_comp_toks,
                att_prompt_toks,
                att_wall_s,
                att_tok_s,
                att_ttft_ms,
                target_segment,
                expected_cut_us,
                theoretical_floor_us,
            ),
        )
        self._log_event(
            candidate_id,
            "start_candidate",
            stage="local",
            status=CandidateStatus.PROPOSED.value,
            detail=niche_key,
        )
        self._conn.commit()

    def update_stage(
        self,
        candidate_id: str,
        stage: str,
        *,
        screen_gain: float | None = None,
        metric_delta: str | None = None,
    ) -> None:
        fields = ["stage = ?"]
        params: list[object] = [stage]
        if screen_gain is not None:
            fields.append("screen_gain = ?")
            params.append(screen_gain)
        if metric_delta is not None:
            fields.append("metric_delta = ?")
            params.append(metric_delta)
        params.append(candidate_id)
        self._conn.execute(
            f"UPDATE candidates SET {', '.join(fields)} WHERE candidate_id = ?",
            params,
        )
        self._log_event(
            candidate_id,
            "update_stage",
            stage=stage,
            detail=metric_delta or "",
        )
        self._conn.commit()

    def _sync_stepping_stone(self, candidate_id: str) -> None:
        row = self._conn.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
        if row is None:
            return
        status = CandidateStatus(str(row["status"]))
        gain = float(row["geomean_gain"] or row["screen_gain"] or 0.0)
        speedup = max(0.0, 1.0 + gain) if status in (
            CandidateStatus.ACCEPTED,
            CandidateStatus.VERIFY_REJECTED,
            CandidateStatus.SCREEN_REJECTED,
        ) else 0.0
        plane_raw = str(row["plane"] or EvolutionPlane.L2_SCHEDULER.value)
        try:
            plane = EvolutionPlane(plane_raw)
        except ValueError:
            plane = EvolutionPlane.L2_SCHEDULER

        patch_bytes = bytes(row["patch"] or b"")
        patch_text = patch_bytes.decode("utf-8", errors="replace")[:4000]
        is_accepted = status == CandidateStatus.ACCEPTED
        is_stepping = (
            status == CandidateStatus.VERIFY_REJECTED and gain > 0.005
        )
        hypothesis = str(row["hypothesis"] or "").strip() or "Unannotated source mutation"
        patch_summary = str(row["patch_summary"] or "").strip()
        if not patch_summary:
            files = json.loads(str(row["changed_files"] or "[]"))
            patch_summary = (
                f"{', '.join(files)} ({int(row['changed_lines'] or 0)} LOC)"
                if files
                else f"status={status.value}"
            )
        metric_delta = str(row["metric_delta"] or "").strip() or (
            f"geomean={gain:+.2%}" if gain else status.value
        )
        failure_reason = _summarize_failure_reason(str(row["failure_reason"] or ""))

        node = LineageNode(
            node_id=str(row["candidate_id"]),
            parent_id=str(row["parent_id"]) if row["parent_id"] else None,
            generation=int(row["generation"]),
            plane=plane,
            target_name="xengine_deepseek_v41",
            niche_key=str(row["niche_key"] or "(plane=auto,target=deepseek_v41)"),
            source_code=patch_text or f"# {candidate_id}",
            loc=int(row["changed_lines"] or 0),
            score=float(row["net_gate_ratio"] or speedup),
            speedup=round(speedup, 4),
            accepted_by_gate=is_accepted,
            is_stepping_stone=is_stepping,
            hypothesis=hypothesis,
            patch_summary=patch_summary,
            metric_delta=metric_delta,
            failure_root_cause=failure_reason,
            metadata={
                "status": status.value,
                "geomean_gain": float(row["geomean_gain"] or 0.0),
                "screen_gain": float(row["screen_gain"] or 0.0),
                "evidence_dir": str(row["evidence_dir"] or ""),
            },
        )
        self.stepping_stones.record_node(node)

    def finish_candidate(
        self,
        candidate_id: str,
        status: CandidateStatus,
        evidence_dir: str,
        failure_reason: str,
        *,
        geomean_gain: float | None = None,
        net_gate_ratio: float | None = None,
        metric_delta: str | None = None,
        gpu_hours: float | None = None,
    ) -> None:
        compact_reason = (
            _summarize_failure_reason(failure_reason) if failure_reason.strip() else ""
        )
        fields = ["status = ?", "evidence_dir = ?", "failure_reason = ?"]
        params: list[object] = [status.value, evidence_dir, compact_reason]
        if geomean_gain is not None:
            fields.append("geomean_gain = ?")
            params.append(geomean_gain)
        if net_gate_ratio is not None:
            fields.append("net_gate_ratio = ?")
            params.append(net_gate_ratio)
        if metric_delta is not None:
            fields.append("metric_delta = ?")
            params.append(metric_delta)
        if gpu_hours is not None and gpu_hours >= 0.0:
            fields.append("gpu_hours = ?")
            params.append(gpu_hours)
        params.append(candidate_id)
        self._conn.execute(
            f"UPDATE candidates SET {', '.join(fields)} WHERE candidate_id = ?",
            params,
        )
        self._log_event(
            candidate_id,
            "finish_candidate",
            status=status.value,
            detail=compact_reason,
        )
        if status not in (CandidateStatus.PROPOSED, CandidateStatus.ACCEPTED) and self._conn.execute(
            "SELECT 1 FROM research_forecasts WHERE candidate_id=?", (candidate_id,)
        ).fetchone():
            self._log_event(
                candidate_id, "retry_condition", status=status.value,
                detail=json.dumps(failure_lesson(status, failure_reason)),
            )
        self._conn.commit()
        self._sync_stepping_stone(candidate_id)

    def accept_candidate(
        self,
        candidate_id: str,
        evidence_dir: str,
        geomean_gain: float,
        *,
        net_gate_ratio: float = 1.0,
        metric_delta: str = "",
        gpu_hours: float | None = None,
        gate_contract_json: str = "",
    ) -> None:
        self._conn.execute(
            """
            UPDATE candidates
            SET status = ?, evidence_dir = ?, geomean_gain = ?, net_gate_ratio = ?,
                metric_delta = CASE WHEN ? != '' THEN ? ELSE metric_delta END,
                gpu_hours = CASE WHEN ? IS NOT NULL AND ? >= 0 THEN ? ELSE gpu_hours END,
                failure_reason = '', stage = 'done'
            WHERE candidate_id = ?
            """,
            (
                CandidateStatus.ACCEPTED.value,
                evidence_dir,
                geomean_gain,
                net_gate_ratio,
                metric_delta,
                metric_delta,
                gpu_hours,
                gpu_hours,
                gpu_hours,
                candidate_id,
            ),
        )
        self._log_event(
            candidate_id,
            "accept_candidate",
            stage="done",
            status=CandidateStatus.ACCEPTED.value,
            detail=metric_delta,
        )
        self._conn.commit()
        self._sync_stepping_stone(candidate_id)
        row = self._conn.execute(
            "SELECT upstream_sha, gate_contract_sha256 FROM candidates WHERE candidate_id = ?",
            (candidate_id,),
        ).fetchone()
        if row is not None:
            upstream_sha = str(row["upstream_sha"] or "")
            gate_sha = str(row["gate_contract_sha256"] or "")
            patches = self.accepted_patches(upstream_sha=upstream_sha or None)
            self.record_incumbent(
                upstream_sha=upstream_sha,
                patch_stack_hash=compute_patch_stack_hash(patches),
                gate_contract_sha256=gate_sha,
                gate_contract_json=gate_contract_json,
                candidate_id=candidate_id,
                event_kind="promotion",
                geomean_gain_vs_previous=geomean_gain,
                note=metric_delta,
            )

    def get_candidate(self, candidate_id: str) -> dict[str, Any]:
        row = self._conn.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
        if row is None:
            raise KeyError(candidate_id)
        return dict(row)

    def accepted_patches(self, upstream_sha: str | None = None) -> list[bytes]:
        if upstream_sha:
            rows = self._conn.execute(
                """
                SELECT patch FROM candidates
                WHERE status = ? AND upstream_sha = ?
                ORDER BY generation ASC, candidate_id ASC
                """,
                (CandidateStatus.ACCEPTED.value, upstream_sha),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT patch FROM candidates
                WHERE status = ? ORDER BY generation ASC, candidate_id ASC
                """,
                (CandidateStatus.ACCEPTED.value,),
            ).fetchall()
        return [bytes(row["patch"]) for row in rows if bytes(row["patch"])]

    def current_parent(self, upstream_sha: str | None = None) -> str | None:
        if upstream_sha:
            row = self._conn.execute(
                """
                SELECT candidate_id FROM candidates
                WHERE status = ? AND upstream_sha = ?
                ORDER BY generation DESC, candidate_id DESC LIMIT 1
                """,
                (CandidateStatus.ACCEPTED.value, upstream_sha),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT candidate_id FROM candidates
                WHERE status = ? ORDER BY generation DESC, candidate_id DESC LIMIT 1
                """,
                (CandidateStatus.ACCEPTED.value,),
            ).fetchone()
        return None if row is None else str(row["candidate_id"])

    def next_generation(self) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(generation), 0) + 1 AS next_generation FROM candidates"
        ).fetchone()
        assert row is not None
        return int(row["next_generation"])

    def list_candidates(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM candidates ORDER BY generation ASC, candidate_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def tree_candidates(self) -> list[dict[str, Any]]:
        """Keep independent adjudications out of proposer patches and repair evidence."""
        return [row for row in self.list_candidates() if not is_evalith_origin(row.get("origin"))]

    def set_tree_lineage(
        self,
        candidate_id: str,
        *,
        origin: str,
        repair_of: str = "",
        composition_key: str = "",
        upstream_sha: str = "",
    ) -> None:
        """Record tree-search branch provenance prior to proposer execution so failed repairs/compositions never loop."""
        self._conn.execute(
            """
            UPDATE candidates
            SET origin = ?,
                repair_of = CASE WHEN ? != '' THEN ? ELSE repair_of END,
                composition_key = CASE WHEN ? != '' THEN ? ELSE composition_key END,
                upstream_sha = CASE WHEN ? != '' THEN ? ELSE upstream_sha END
            WHERE candidate_id = ?
            """,
            (
                origin,
                repair_of,
                repair_of,
                composition_key,
                composition_key,
                upstream_sha,
                upstream_sha,
                candidate_id,
            ),
        )
        detail_parts = [f"origin={origin}"]
        if repair_of:
            detail_parts.append(f"repair_of={repair_of}")
        if composition_key:
            detail_parts.append(f"composition_key={composition_key}")
        self._log_event(
            candidate_id,
            "tree_branch_selected",
            stage="propose",
            status=origin,
            detail=", ".join(detail_parts),
        )
        self._conn.commit()

    def attempted_composition_keys(
        self,
        *,
        upstream_sha: str = "",
        parent_id: str | None = None,
    ) -> set[str]:
        """Return all stepping-stone `composition_key` pairs already attempted under `(upstream_sha, parent_id)`."""
        rows = self._conn.execute(
            """
            SELECT composition_key, upstream_sha, niche_key
            FROM candidates
            WHERE parent_id IS ?
            """,
            (parent_id,),
        ).fetchall()
        keys: set[str] = set()
        for row in rows:
            row_up = str(row["upstream_sha"] or "")
            if upstream_sha and row_up and row_up != upstream_sha:
                continue
            comp_key = str(row["composition_key"] or "").strip()
            if comp_key:
                keys.add(comp_key)
                continue
            niche = str(row["niche_key"] or "").strip()
            if niche.startswith("(plane=composite,pair=") and niche.endswith(")"):
                keys.add(niche[len("(plane=composite,pair=") : -1])
        return keys

    def repair_attempt_counts(
        self,
        *,
        upstream_sha: str = "",
        parent_id: str | None = None,
        exclude_candidate_id: str | None = None,
    ) -> dict[str, int]:
        """Return how many surgical repair attempts have been spawned per target candidate under `(upstream_sha, parent_id)`."""
        rows = self._conn.execute(
            """
            SELECT candidate_id, repair_of, upstream_sha
            FROM candidates
            WHERE parent_id IS ? AND repair_of != ''
            """,
            (parent_id,),
        ).fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            cid = str(row["candidate_id"] or "")
            if exclude_candidate_id and cid == exclude_candidate_id:
                continue
            row_up = str(row["upstream_sha"] or "")
            if upstream_sha and row_up and row_up != upstream_sha:
                continue
            target_id = str(row["repair_of"] or "").strip()
            if target_id:
                counts[target_id] = counts.get(target_id, 0) + 1
        return counts

    def evidence_dir(self, candidate_id: str) -> str:
        row = self._conn.execute(
            "SELECT evidence_dir FROM candidates WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
        if row is None:
            raise KeyError(candidate_id)
        return str(row["evidence_dir"])

    def compressed_lineage_memory(
        self,
        limit: int = 8,
        *,
        for_proposer: bool = False,
        hidden_tier_labels: set[str] | frozenset[str] = frozenset(),
        exclude_candidate_id: str | None = None,
    ) -> str:
        """
        Formats historical xengine candidates as AIDE^2 16x compressed 4-tuples
        ([Hypothesis, PatchSummary, MetricDelta, FailureRootCause]).
        Falls back to candidate rows if any legacy rows were never synced into lineage_nodes.
        Excludes ``exclude_candidate_id`` and unpopulated in-flight ``register_attempt``
        placeholders so the current generation's empty shell never leaks into its own prompt.
        """
        candidates = self.list_candidates()
        independent = {
            str(row["candidate_id"]) for row in candidates
            if for_proposer and is_evalith_origin(row.get("origin"))
        }
        nodes = [
            n
            for n in self.stepping_stones.list_nodes(target_name="xengine_deepseek_v41")
            if n.node_id not in independent and not (exclude_candidate_id and n.node_id == exclude_candidate_id)
        ][-limit:]
        synced_ids = {n.node_id for n in nodes}
        lines = [n.to_compressed_4tuple() for n in nodes]
        for row in candidates[-limit:]:
            cid = str(row["candidate_id"])
            if cid in independent or cid in synced_ids or (exclude_candidate_id and cid == exclude_candidate_id):
                continue
            status = str(row["status"])
            raw_hyp = str(row.get("hypothesis") or "").strip()
            raw_summary = str(row.get("patch_summary") or "").strip()
            raw_patch = bytes(row.get("patch") or b"")
            if (
                status == CandidateStatus.PROPOSED.value
                and not raw_patch
                and not raw_hyp
                and not raw_summary
            ):
                continue
            hyp = raw_hyp or "legacy candidate"
            summary = raw_summary or "unannotated patch"
            delta = str(row.get("metric_delta") or f"gain={float(row['geomean_gain']):+.2%}")
            reason = str(row.get("failure_reason") or "None")
            lines.append(
                f"[{cid} gen={row['generation']} {status.upper()}] "
                f"Hyp: {hyp} | Patch: {summary} | Delta: {delta} | RootCause: {reason}"
            )
        rendered = "\n".join(lines[-limit:]) if lines else "None"
        if hidden_tier_labels and rendered != "None":
            pattern = re.compile(
                r"\b(?:" + "|".join(re.escape(lbl) for lbl in sorted(hidden_tier_labels)) + r")\b"
            )
            rendered = pattern.sub("verify_tier", rendered)
        return rendered

    @staticmethod
    def _local_rejection_signature(reason: str) -> str | None:
        """Normalize a ``local_rejected`` reason into a repeatable-failure signature.

        Returns ``None`` for cascading Premise 2-strike self-rejections so they do not
        double-count against the underlying niche.
        """
        cleaned = " ".join(reason.split()).strip()
        if not cleaned or "Premise 2-strike circuit breaker" in cleaned:
            return None
        m_formal = re.search(
            r"Formal verification REJECTED:\s*([A-Z0-9_]+)", cleaned
        )
        if m_formal:
            return f"formal:{m_formal.group(1)}"
        m_redteam = re.search(r"Red-Team gate rejected patch:\s*([^;|]+)", cleaned)
        if m_redteam:
            return f"redteam:{m_redteam.group(1).strip()[:80]}"
        m_local_gate = re.search(r"Local gate\s+(.+?)\s+exited\s+-?\d+", cleaned)
        if m_local_gate:
            return f"local_gate:{m_local_gate.group(1).strip()[:80]}"
        if cleaned.startswith("Dispatch verification"):
            return f"dispatch:{cleaned[:80]}"
        return f"local:{cleaned[:80]}"

    def blocked_niches(
        self,
        strike_limit: int = 2,
        parent_id: str | None = None,
        exclude_candidate_id: str | None = None,
        *, upstream_sha: str = "",
    ) -> dict[str, list[str]]:
        """
        Implements vstack's 'Attack the Premise' 2-strike rule: tracks consecutive
        gate rejections per explicit `niche_key` under the active `parent_id`.
        - Empirical GPU rejections (`screen_rejected`, `verify_rejected`) always count
          as premise strikes against the niche.
        - Fast static/local rejections (`local_rejected`) count toward a strike streak
          only when the proposer repeats the same normalized failure signature (e.g.,
          hitting the same formal clause twice), so two distinct 2-second formal
          guardrails during campaign exploration do not prematurely lock out the niche.
        - Infrastructure failures (`failed`) and empty-patch proposer crashes do not
          count as premise strikes.
        """
        rows = self._conn.execute(
            """
            SELECT candidate_id, niche_key, status, failure_reason, patch, origin, upstream_sha
            FROM candidates
            WHERE parent_id IS ?
            ORDER BY generation ASC, candidate_id ASC
            """,
            (parent_id,),
        ).fetchall()
        empirical_streaks: dict[str, list[str]] = {}
        local_sig_streaks: dict[str, dict[str, list[str]]] = {}
        empirical_rejected = {
            CandidateStatus.SCREEN_REJECTED.value,
            CandidateStatus.VERIFY_REJECTED.value,
        }
        for row in rows:
            cid = str(row["candidate_id"])
            if exclude_candidate_id and cid == exclude_candidate_id:
                continue
            independent = is_evalith_origin(row["origin"])
            if independent and (not upstream_sha or row["upstream_sha"] != upstream_sha):
                continue
            niche = str(row["niche_key"] or "").strip()
            if not niche or niche == "(plane=auto,target=deepseek_v41)":
                continue
            status = str(row["status"])
            reason = str(row["failure_reason"] or status).strip()
            visible = reason
            if independent and status in empirical_rejected | {CandidateStatus.LOCAL_REJECTED.value}:
                visible = failure_lesson(CandidateStatus(status), reason)["mechanism"]
            if status == CandidateStatus.ACCEPTED.value:
                empirical_streaks[niche] = []
                local_sig_streaks[niche] = {}
            elif not bytes(row["patch"] or b""):
                continue
            elif status in empirical_rejected:
                empirical_streaks.setdefault(niche, []).append(visible)
            elif status == CandidateStatus.LOCAL_REJECTED.value:
                sig = self._local_rejection_signature(reason)
                if sig is not None:
                    local_sig_streaks.setdefault(niche, {}).setdefault(sig, []).append(visible)

        blocked: dict[str, list[str]] = {}
        for niche in set(empirical_streaks) | set(local_sig_streaks):
            emp = empirical_streaks.get(niche, [])
            if len(emp) >= strike_limit:
                blocked[niche] = emp
                continue
            repeated_local = [
                reasons
                for reasons in local_sig_streaks.get(niche, {}).values()
                if len(reasons) >= strike_limit
            ]
            if repeated_local:
                blocked[niche] = max(repeated_local, key=len)
        return blocked

    def record_envelope_gap(self, gap: EnvelopeGap) -> EnvelopeGap:
        """Persist an explicit capability/envelope gap alongside candidate lineage."""
        recorded = self.envelope_log.record(gap)
        if gap.candidate_id:
            self._log_event(
                gap.candidate_id,
                "envelope_gap",
                stage="envelope",
                status=gap.category.value,
                detail=f"{gap.blocked_by_boundary}: {gap.attempted_optimization}",
            )
            self._conn.commit()
        return recorded

    def list_envelope_gaps(self) -> list[EnvelopeGap]:
        return self.envelope_log.list_gaps()

    def record_manual_override(
        self,
        *,
        new_sha: str,
        reason: str,
        active_gate_config: dict[str, Any],
        previous_sha: str = "",
        candidate_id: str = "",
    ) -> dict[str, Any]:
        """Record an explicit append-only manual baseline override with rationale and active gate thresholds."""
        clean_sha = new_sha.strip()
        clean_reason = reason.strip()
        if not clean_sha:
            raise ValueError("manual baseline override requires a non-empty new_sha")
        if not clean_reason:
            raise ValueError("manual baseline override requires a non-empty reason")
        canonical_gate = json.dumps(active_gate_config, sort_keys=True, separators=(",", ":"))
        gate_sha = hashlib.sha256(canonical_gate.encode("utf-8")).hexdigest()
        cur = self._conn.execute(
            """
            INSERT INTO baseline_overrides (
                previous_sha, new_sha, reason, active_gate_config, gate_contract_sha256, candidate_id
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                previous_sha.strip(),
                clean_sha,
                clean_reason,
                canonical_gate,
                gate_sha,
                candidate_id.strip(),
            ),
        )
        override_id = int(cur.lastrowid or 0)
        self._log_event(
            candidate_id.strip() or f"override-{override_id}",
            "manual_baseline_override",
            stage="baseline",
            status="override",
            detail=f"{previous_sha.strip() or '<none>'} -> {clean_sha}: {clean_reason}",
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM baseline_overrides WHERE override_id = ?", (override_id,)
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_baseline_overrides(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM baseline_overrides ORDER BY override_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def verify_baseline_lineage(self, upstream_sha: str) -> tuple[bool, str]:
        """
        Verify that `upstream_sha` is either the initial archive baseline, matches an
        accepted lineage SHA, or was explicitly recorded via `record_manual_override`.
        """
        clean_sha = upstream_sha.strip()
        if not clean_sha:
            return True, "no upstream_sha provided"
        known_shas = [
            str(row["upstream_sha"])
            for row in self._conn.execute(
                "SELECT DISTINCT upstream_sha FROM candidates WHERE upstream_sha != ''"
            ).fetchall()
        ]
        override_shas = [
            str(row["new_sha"])
            for row in self._conn.execute(
                "SELECT new_sha FROM baseline_overrides ORDER BY override_id ASC"
            ).fetchall()
        ]
        if not known_shas and not override_shas:
            return True, f"initial baseline {clean_sha}"
        if clean_sha in known_shas or clean_sha in override_shas:
            return True, f"baseline {clean_sha} is anchored in archive lineage"
        latest_prev = override_shas[-1] if override_shas else known_shas[-1]
        return (
            False,
            f"unrecorded baseline advance from `{latest_prev}` to `{clean_sha}` without "
            "an ACCEPTED archive lineage entry or explicit manual override record",
        )

    def origin_stats(self) -> dict[str, Any]:
        """Compute autonomous vs human-override patch attribution ratios across archived candidates."""
        rows = self.list_candidates()
        by_origin: dict[str, dict[str, int]] = {}
        total_accepted = 0
        autonomous_accepted = 0
        autonomous_origins = {"proposer", "scout_synthesized"}
        for row in rows:
            origin = str(row.get("origin") or "proposer").strip() or "proposer"
            bucket = by_origin.setdefault(origin, {"attempts": 0, "accepted": 0})
            bucket["attempts"] += 1
            if str(row.get("status", "")) == CandidateStatus.ACCEPTED.value:
                bucket["accepted"] += 1
                total_accepted += 1
                if origin in autonomous_origins:
                    autonomous_accepted += 1
        ratio = (autonomous_accepted / total_accepted) if total_accepted > 0 else 0.0
        return {
            "total_candidates": len(rows),
            "total_accepted": total_accepted,
            "autonomous_accepted": autonomous_accepted,
            "autonomous_accepted_ratio": round(ratio, 4),
            "by_origin": by_origin,
            "manual_overrides": len(self.list_baseline_overrides()),
        }

    def record_incumbent(
        self,
        *,
        upstream_sha: str,
        patch_stack_hash: str,
        gate_contract_sha256: str = "",
        gate_contract_json: str = "",
        candidate_id: str = "",
        event_kind: str = "promotion",
        is_anchor: bool = False,
        verified_vs_previous: bool = True,
        geomean_gain_vs_previous: float = 0.0,
        note: str = "",
    ) -> dict[str, Any]:
        """Record an explicit incumbent triple `(upstream_sha, patch_stack_hash, gate_contract_sha256)`."""
        prev = self.current_incumbent()
        parent_inc_id = int(prev["incumbent_id"]) if prev is not None else None
        anchor_flag = 1 if (is_anchor or prev is None and event_kind == "initial_anchor") else 0
        cur = self._conn.execute(
            """
            INSERT INTO incumbents (
                upstream_sha, patch_stack_hash, gate_contract_sha256, gate_contract_json,
                parent_incumbent_id, candidate_id, event_kind, is_anchor,
                verified_vs_previous, geomean_gain_vs_previous, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                upstream_sha.strip(),
                patch_stack_hash.strip(),
                gate_contract_sha256.strip(),
                gate_contract_json or "{}",
                parent_inc_id,
                candidate_id.strip(),
                event_kind.strip(),
                anchor_flag,
                1 if verified_vs_previous else 0,
                float(geomean_gain_vs_previous),
                note.strip()[:500],
            ),
        )
        inc_id = int(cur.lastrowid or 0)
        self._log_event(
            candidate_id.strip() or f"incumbent-{inc_id}",
            f"incumbent_{event_kind.strip()}",
            stage="incumbent",
            status="active",
            detail=(
                f"sha={upstream_sha.strip() or '-'} stack={patch_stack_hash[:12]} "
                f"gate={gate_contract_sha256[:12] or '-'}"
            ),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM incumbents WHERE incumbent_id = ?", (inc_id,)
        ).fetchone()
        assert row is not None
        return dict(row)

    def ensure_initial_anchor(
        self,
        *,
        upstream_sha: str,
        gate_contract_sha256: str = "",
        gate_contract_json: str = "",
    ) -> dict[str, Any]:
        """Ensure the archive has an immutable initial frozen anchor incumbent."""
        existing = self.anchor_incumbent()
        if existing is not None:
            return existing
        return self.record_incumbent(
            upstream_sha=upstream_sha,
            patch_stack_hash=compute_patch_stack_hash([]),
            gate_contract_sha256=gate_contract_sha256,
            gate_contract_json=gate_contract_json,
            event_kind="initial_anchor",
            is_anchor=True,
            verified_vs_previous=True,
            geomean_gain_vs_previous=0.0,
            note="initial frozen anchor baseline",
        )

    def current_incumbent(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM incumbents ORDER BY incumbent_id DESC LIMIT 1"
        ).fetchone()
        return None if row is None else dict(row)

    def anchor_incumbent(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM incumbents WHERE is_anchor = 1 ORDER BY incumbent_id ASC LIMIT 1"
        ).fetchone()
        return None if row is None else dict(row)

    def list_incumbents(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM incumbents ORDER BY incumbent_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def record_rebase(
        self,
        *,
        new_upstream_sha: str,
        gate_contract_sha256: str,
        gate_contract_json: str = "{}",
        verified_non_regression: bool,
        rebase_geomean_gain: float,
        new_patches: list[bytes] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """
        Advance the incumbent onto a rebased upstream SHA only after verifying
        that the new baseline does not regress against the previous incumbent.
        """
        if not new_upstream_sha.strip():
            raise ValueError("rebase requires a non-empty new_upstream_sha")
        if not verified_non_regression:
            raise ValueError(
                "rebase refused: new baseline must be verified non-regressing against previous incumbent"
            )
        stack_hash = compute_patch_stack_hash(new_patches or [])
        return self.record_incumbent(
            upstream_sha=new_upstream_sha,
            patch_stack_hash=stack_hash,
            gate_contract_sha256=gate_contract_sha256,
            gate_contract_json=gate_contract_json,
            event_kind="rebase",
            verified_vs_previous=True,
            geomean_gain_vs_previous=rebase_geomean_gain,
            note=note or f"verified rebase to {new_upstream_sha} ({rebase_geomean_gain:+.2%})",
        )

    def record_anchor_check(
        self,
        *,
        incumbent_id: int,
        measured_gain_vs_anchor: float,
        passed: bool,
        detail: str = "",
    ) -> dict[str, Any]:
        """Record a direct comparison between the current incumbent and the initial frozen anchor."""
        anchor = self.anchor_incumbent()
        if anchor is None:
            raise RuntimeError("no initial anchor incumbent recorded in archive")
        anchor_id = int(anchor["incumbent_id"])
        cur = self._conn.execute(
            """
            INSERT INTO anchor_checks (
                incumbent_id, anchor_incumbent_id, measured_gain_vs_anchor, passed, detail
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                incumbent_id,
                anchor_id,
                float(measured_gain_vs_anchor),
                1 if passed else 0,
                detail.strip()[:500],
            ),
        )
        self._conn.execute(
            "UPDATE incumbents SET verified_vs_anchor_gain = ? WHERE incumbent_id = ?",
            (float(measured_gain_vs_anchor), incumbent_id),
        )
        self._log_event(
            f"incumbent-{incumbent_id}",
            "anchor_check",
            stage="incumbent",
            status="passed" if passed else "failed",
            detail=f"vs anchor #{anchor_id}: {measured_gain_vs_anchor:+.2%} {detail}".strip(),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM anchor_checks WHERE check_id = ?", (int(cur.lastrowid or 0),)
        ).fetchone()
        assert row is not None
        return dict(row)

    def list_anchor_checks(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM anchor_checks ORDER BY check_id ASC"
        ).fetchall()
        return [dict(row) for row in rows]

    def screening_calibration_stats(self) -> dict[str, Any]:
        """
        Measure predictive fidelity of each screening funnel stage:
        - screen pass rate & screen->verify false-positive rate
        - mean screen-to-verify gain decay (screen_gain - verify_gain)
        - verified serving gain per GPU-hour across all trials (including rejected/failed runs)
        """
        rows = self.list_candidates()
        screen_rejected = 0
        reached_verify = 0
        verify_accepted = 0
        verify_rejected = 0
        screen_gains_verified: list[float] = []
        verify_gains_verified: list[float] = []
        decays: list[float] = []
        total_gpu_hours = 0.0
        total_accepted_gain = 0.0

        for row in rows:
            status = str(row.get("status", ""))
            total_gpu_hours += max(0.0, float(row.get("gpu_hours") or 0.0))
            if status == CandidateStatus.SCREEN_REJECTED.value:
                screen_rejected += 1
            elif status in (CandidateStatus.ACCEPTED.value, CandidateStatus.VERIFY_REJECTED.value):
                reached_verify += 1
                s_gain = float(row.get("screen_gain") or 0.0)
                v_gain = float(row.get("geomean_gain") or 0.0)
                screen_gains_verified.append(s_gain)
                verify_gains_verified.append(v_gain)
                decays.append(s_gain - v_gain)
                if status == CandidateStatus.ACCEPTED.value:
                    verify_accepted += 1
                    total_accepted_gain += v_gain
                else:
                    verify_rejected += 1

        screen_total = screen_rejected + reached_verify
        screen_pass_rate = (reached_verify / screen_total) if screen_total > 0 else 0.0
        screen_fp_rate = (verify_rejected / reached_verify) if reached_verify > 0 else 0.0
        mean_screen_gain = (
            sum(screen_gains_verified) / len(screen_gains_verified)
            if screen_gains_verified
            else 0.0
        )
        mean_verify_gain = (
            sum(verify_gains_verified) / len(verify_gains_verified)
            if verify_gains_verified
            else 0.0
        )
        mean_decay = (sum(decays) / len(decays)) if decays else 0.0
        gain_per_gpu_hr = (
            total_accepted_gain / total_gpu_hours if total_gpu_hours > 0.0 else None
        )
        return {
            "screen_evaluated": screen_total,
            "screen_rejected": screen_rejected,
            "reached_verify": reached_verify,
            "verify_accepted": verify_accepted,
            "verify_rejected": verify_rejected,
            "screen_pass_rate": round(screen_pass_rate, 4),
            "screen_false_positive_rate": round(screen_fp_rate, 4),
            "mean_screen_gain": round(mean_screen_gain, 4),
            "mean_verify_gain": round(mean_verify_gain, 4),
            "mean_screen_to_verify_decay": round(mean_decay, 4),
            "total_gpu_hours": round(total_gpu_hours, 4),
            "verified_gain_per_gpu_hour": (
                round(gain_per_gpu_hr, 4) if gain_per_gpu_hr is not None else None
            ),
        }

    def record_fact_injections(self, fact_ids: list[str] | tuple[str, ...]) -> None:
        """Increment injection counters for capsules rendered into a Proposer prompt."""
        clean = [fid.strip() for fid in fact_ids if fid and fid.strip()]
        if not clean:
            return
        with self._conn:
            for fid in dict.fromkeys(clean):
                self._conn.execute(
                    """
                    INSERT INTO knowledge_roi (item_kind, item_id, injected_count, last_seen_at)
                    VALUES ('fact', ?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(item_kind, item_id) DO UPDATE SET
                        injected_count = injected_count + 1,
                        last_seen_at = CURRENT_TIMESTAMP
                    """,
                    (fid,),
                )

    def record_fact_accepted_outcomes(
        self, fact_ids: list[str] | tuple[str, ...]
    ) -> None:
        """Attribute an ACCEPTED candidate outcome to the capsules injected during its proposal."""
        clean = [fid.strip() for fid in fact_ids if fid and fid.strip()]
        if not clean:
            return
        with self._conn:
            for fid in dict.fromkeys(clean):
                self._conn.execute(
                    """
                    INSERT INTO knowledge_roi (
                        item_kind, item_id, accepted_after_inject_count, last_seen_at
                    )
                    VALUES ('fact', ?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(item_kind, item_id) DO UPDATE SET
                        accepted_after_inject_count = accepted_after_inject_count + 1,
                        last_seen_at = CURRENT_TIMESTAMP
                    """,
                    (fid,),
                )

    def record_guard_blocks(self, rule_ids: list[str] | tuple[str, ...]) -> None:
        """Increment block counters whenever a Ring-1 DeclarativeGuardSpec rejects a candidate."""
        clean = [rid.strip() for rid in rule_ids if rid and rid.strip()]
        if not clean:
            return
        with self._conn:
            for rid in dict.fromkeys(clean):
                self._conn.execute(
                    """
                    INSERT INTO knowledge_roi (
                        item_kind, item_id, guard_block_count, last_seen_at
                    )
                    VALUES ('guard', ?, 1, CURRENT_TIMESTAMP)
                    ON CONFLICT(item_kind, item_id) DO UPDATE SET
                        guard_block_count = guard_block_count + 1,
                        last_seen_at = CURRENT_TIMESTAMP
                    """,
                    (rid,),
                )

    def list_knowledge_roi(self, *, min_injections_for_dead: int = 20) -> dict[str, Any]:
        """Summarize capsule/guard ROI telemetry and identify zero-yield dead capsules."""
        rows = self._conn.execute(
            """
            SELECT item_kind, item_id, injected_count, accepted_after_inject_count,
                   guard_block_count, last_seen_at
            FROM knowledge_roi
            ORDER BY item_kind ASC, item_id ASC
            """
        ).fetchall()
        facts: list[dict[str, Any]] = []
        guards: list[dict[str, Any]] = []
        dead_fact_ids: list[str] = []
        for r in rows:
            entry = {
                "item_id": str(r["item_id"]),
                "injected_count": int(r["injected_count"]),
                "accepted_after_inject_count": int(r["accepted_after_inject_count"]),
                "guard_block_count": int(r["guard_block_count"]),
                "last_seen_at": str(r["last_seen_at"]),
            }
            if str(r["item_kind"]) == "fact":
                facts.append(entry)
                if (
                    int(r["injected_count"]) >= min_injections_for_dead
                    and int(r["accepted_after_inject_count"]) == 0
                ):
                    dead_fact_ids.append(str(r["item_id"]))
            else:
                guards.append(entry)
        return {
            "facts": facts,
            "guards": guards,
            "dead_fact_ids": dead_fact_ids,
        }

    def list_proposer_backends(self) -> list[str]:
        """Return recorded non-empty per-candidate proposer backend labels in creation order."""
        rows = self._conn.execute(
            """
            SELECT proposer_backend FROM candidates
            WHERE proposer_backend != ''
            ORDER BY generation ASC, candidate_id ASC
            """
        ).fetchall()
        return [str(r["proposer_backend"]) for r in rows]

    def record_proposer_session(
        self,
        attestation: ProposerSessionAttestation,
        *,
        candidate_id: str = "",
        generation: int | None = None,
        role: str = "builder",
        outcome: str = "succeeded",
        error: str = "",
        traffic_scope: str = "",
    ) -> int:
        """Append one actual proposer invocation (scout/advisor/builder/worker/fixer/failed)."""
        cid = candidate_id or attestation.candidate_id
        gen = generation if generation is not None else attestation.generation
        eff_role = (role or attestation.session_role or "builder").strip().lower()
        eff_outcome = (outcome or attestation.session_outcome or "succeeded").strip().lower()
        cur = self._conn.execute(
            """
            INSERT INTO proposer_sessions (
                candidate_id, generation, role, outcome, proposer_backend, api_base,
                serving_engine, engine_commit_sha, engine_image_digest, engine_instance_id,
                endpoint_verified, attestation_conflict, attestation_error,
                completion_tokens, prompt_tokens, propose_wall_s,
                decode_tok_s, ttft_ms, error, traffic_scope
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                gen,
                eff_role,
                eff_outcome,
                attestation.proposer_backend.strip().lower(),
                attestation.api_base.strip(),
                attestation.serving_engine.strip().lower(),
                attestation.engine_commit_sha.strip(),
                attestation.engine_image_digest.strip(),
                attestation.engine_instance_id.strip(),
                1 if attestation.is_verified_self_hosted else 0,
                1 if attestation.attestation_conflict else 0,
                attestation.attestation_error[:400],
                max(0, int(attestation.completion_tokens)),
                max(0, int(attestation.prompt_tokens)),
                max(0.0, float(attestation.propose_wall_s)),
                attestation.decode_tok_s,
                attestation.ttft_ms,
                error[:400],
                traffic_scope,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def traffic_history(self, scope: str, generation: int) -> list[RequestCost]:
        """Only the contiguous tail from one attested serving instance is comparable."""
        if not scope:
            return []
        rows = self._conn.execute(
            """
            SELECT generation, traffic_scope, endpoint_verified, attestation_conflict,
                   attestation_error, serving_engine, engine_commit_sha, engine_image_digest,
                   engine_instance_id, prompt_tokens, completion_tokens, propose_wall_s,
                   ttft_ms, outcome
            FROM proposer_sessions
            WHERE role IN ('builder','surgical_repair') AND generation < ?
            ORDER BY session_id DESC LIMIT ?
            """,
            (generation, 2 * WINDOW),
        )
        samples: list[RequestCost] = []
        identity = None
        for row in rows:
            key = (
                row["serving_engine"],
                row["engine_commit_sha"],
                row["engine_image_digest"],
                row["engine_instance_id"],
            )
            if (
                row["traffic_scope"] != scope
                or row["endpoint_verified"] != 1
                or row["attestation_conflict"]
                or row["attestation_error"]
                or (identity is not None and identity != key)
                or (samples and row["generation"] >= samples[-1].generation)
            ):
                break
            identity = key
            try:
                samples.append(
                    RequestCost.model_validate({k: row[k] for k in RequestCost.model_fields})
                )
            except ValidationError:
                break
        return samples[::-1]

    def list_proposer_sessions(self) -> list[dict[str, Any]]:
        """Return raw append-only proposer session rows in chronological order."""
        rows = self._conn.execute(
            "SELECT * FROM proposer_sessions ORDER BY session_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def list_proposer_attestations(
        self, *, include_legacy_unknown: bool = True
    ) -> list[ProposerSessionAttestation]:
        """Return attested proposer session records from append-only `proposer_sessions` (INF-4).

        Historical `candidates` rows created before `proposer_sessions` existed (excluding
        zero-call `auto_compose` candidates) are appended with `legacy_candidate_fallback=True`
        when `include_legacy_unknown=True` so historical denominators remain explicit and
        unverified rather than silently dropped or falsely promoted.
        """
        out: list[ProposerSessionAttestation] = []
        recorded_cids: set[str] = set()
        sess_rows = self._conn.execute(
            "SELECT * FROM proposer_sessions ORDER BY session_id ASC"
        ).fetchall()
        for r in sess_rows:
            cid = str(r["candidate_id"] or "")
            if cid:
                recorded_cids.add(cid)
            raw_tok_s = r["decode_tok_s"]
            tok_s = (
                float(raw_tok_s)
                if isinstance(raw_tok_s, (int, float))
                and not isinstance(raw_tok_s, bool)
                and float(raw_tok_s) > 0.0
                else None
            )
            raw_ttft = r["ttft_ms"]
            ttft = (
                float(raw_ttft)
                if isinstance(raw_ttft, (int, float))
                and not isinstance(raw_ttft, bool)
                and float(raw_ttft) >= 0.0
                else None
            )
            out.append(
                ProposerSessionAttestation(
                    candidate_id=cid,
                    generation=int(r["generation"]) if r["generation"] is not None else None,
                    proposer_backend=str(r["proposer_backend"] or ""),
                    api_base=str(r["api_base"] or ""),
                    serving_engine=str(r["serving_engine"] or ""),
                    engine_commit_sha=str(r["engine_commit_sha"] or ""),
                    engine_image_digest=str(r["engine_image_digest"] or ""),
                    engine_instance_id=str(r["engine_instance_id"] or ""),
                    endpoint_verified=bool(r["endpoint_verified"]),
                    attestation_conflict=bool(r["attestation_conflict"]),
                    attestation_error=str(r["attestation_error"] or ""),
                    completion_tokens=max(0, int(r["completion_tokens"] or 0)),
                    prompt_tokens=max(0, int(r["prompt_tokens"] or 0)),
                    propose_wall_s=max(0.0, float(r["propose_wall_s"] or 0.0)),
                    decode_tok_s=tok_s,
                    ttft_ms=ttft,
                    session_role=str(r["role"] or "builder"),
                    session_outcome=str(r["outcome"] or "succeeded"),
                    legacy_candidate_fallback=False,
                )
            )

        if include_legacy_unknown:
            cand_rows = self._conn.execute(
                """
                SELECT candidate_id, generation, origin, proposer_backend, proposer_api_base,
                       proposer_serving_engine, proposer_engine_sha,
                       proposer_engine_image_digest, proposer_engine_instance_id,
                       proposer_self_hosted_verified, proposer_completion_tokens,
                       proposer_prompt_tokens, proposer_wall_s,
                       proposer_decode_tok_s, proposer_ttft_ms
                FROM candidates
                WHERE (proposer_backend != '' OR proposer_serving_engine != '')
                  AND LOWER(COALESCE(origin, '')) != 'auto_compose'
                ORDER BY generation ASC, candidate_id ASC
                """
            ).fetchall()
            for r in cand_rows:
                cid = str(r["candidate_id"] or "")
                if cid and cid in recorded_cids:
                    continue
                raw_tok_s = r["proposer_decode_tok_s"]
                tok_s = (
                    float(raw_tok_s)
                    if isinstance(raw_tok_s, (int, float))
                    and not isinstance(raw_tok_s, bool)
                    and float(raw_tok_s) > 0.0
                    else None
                )
                raw_ttft = r["proposer_ttft_ms"]
                ttft = (
                    float(raw_ttft)
                    if isinstance(raw_ttft, (int, float))
                    and not isinstance(raw_ttft, bool)
                    and float(raw_ttft) >= 0.0
                    else None
                )
                out.append(
                    ProposerSessionAttestation(
                        candidate_id=cid,
                        generation=int(r["generation"]) if r["generation"] is not None else None,
                        proposer_backend=str(r["proposer_backend"] or ""),
                        api_base=str(r["proposer_api_base"] or ""),
                        serving_engine=str(r["proposer_serving_engine"] or ""),
                        engine_commit_sha=str(r["proposer_engine_sha"] or ""),
                        engine_image_digest=str(r["proposer_engine_image_digest"] or ""),
                        engine_instance_id=str(r["proposer_engine_instance_id"] or ""),
                        endpoint_verified=bool(r["proposer_self_hosted_verified"]),
                        completion_tokens=max(0, int(r["proposer_completion_tokens"] or 0)),
                        prompt_tokens=max(0, int(r["proposer_prompt_tokens"] or 0)),
                        propose_wall_s=max(0.0, float(r["proposer_wall_s"] or 0.0)),
                        decode_tok_s=tok_s,
                        ttft_ms=ttft,
                        session_role="legacy_candidate",
                        session_outcome="succeeded",
                        legacy_candidate_fallback=True,
                    )
                )
        return out

    def record_self_host_rollout(self, receipt: SelfHostRolloutReceipt) -> int:
        """Persist an auditable self-hosted XEngine rollout/rollback/recovery receipt."""
        cur = self._conn.execute(
            """
            INSERT INTO self_host_rollouts (
                candidate_id, branch_name, target_commit_sha, previous_commit_sha,
                previous_api_base, candidate_api_base,
                status, canary_parity_rate, canary_speedup_ratio,
                rollback_executed, rollback_verified, active_api_base,
                active_commit_sha, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                receipt.candidate_id,
                receipt.branch_name,
                receipt.target_commit_sha,
                receipt.previous_commit_sha,
                receipt.previous_api_base.rstrip("/"),
                receipt.candidate_api_base.rstrip("/"),
                receipt.status,
                receipt.canary_parity_rate,
                receipt.canary_speedup_ratio,
                1 if receipt.rollback_executed else 0,
                1 if receipt.rollback_verified else 0,
                receipt.active_api_base.rstrip("/"),
                receipt.active_commit_sha,
                "; ".join(receipt.reasons)[:600],
            ),
        )
        self._log_event(
            receipt.candidate_id,
            "self_host_rollout",
            stage="rollout",
            status=receipt.status,
            detail=f"target={receipt.target_commit_sha[:12]} active={receipt.active_commit_sha[:12]}",
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def list_self_host_rollouts(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM self_host_rollouts ORDER BY rollout_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    def latest_unresolved_rollout_failure(self, api_base: str = "") -> dict[str, Any] | None:
        """Return the latest unresolved `rollback_failed` row for `api_base` (or across all endpoints if empty).

        Tracks failure/recovery per endpoint strictly by the verified `active_api_base` of a
        resolution receipt (`recovered`, `rolled_out`, or verified `rolled_back`). A failed
        `candidate_api_base` (or non-active `previous_api_base`) is NEVER treated as resolved.
        A `rollback_failed` halt stays active across loop restarts and SQLite reopens until a
        newer verified receipt explicitly attests that endpoint as `active_api_base`.
        """
        norm = api_base.strip().rstrip("/")
        rows = self._conn.execute(
            "SELECT * FROM self_host_rollouts ORDER BY rollout_id DESC"
        ).fetchall()
        resolved_endpoints: set[str] = set()
        legacy_global_resolved = False

        for raw in rows:
            row = dict(raw)
            status = str(row.get("status") or "").strip().lower()
            if status in {"skipped_disabled", "blocked_fail_closed"}:
                continue
            prev_ep = str(row.get("previous_api_base") or "").strip().rstrip("/")
            cand_ep = str(row.get("candidate_api_base") or "").strip().rstrip("/")
            active_ep = str(row.get("active_api_base") or "").strip().rstrip("/")
            is_verified_resolution = status in {"recovered", "rolled_out", "rolled_back"} and (
                status == "rolled_out" or bool(row.get("rollback_verified"))
            )
            verified_ep = active_ep if is_verified_resolution else ""
            is_legacy_empty_resolution = (
                is_verified_resolution and not active_ep and not prev_ep and not cand_ep
            )
            failed_endpoints = {ep for ep in (prev_ep, cand_ep) if ep}

            if norm:
                if status == "rollback_failed":
                    if not failed_endpoints or norm in failed_endpoints:
                        return row
                    continue
                if verified_ep and norm == verified_ep:
                    return None
                if is_legacy_empty_resolution:
                    return None
                continue

            # Global check across all endpoints: match recoveries strictly by the verified
            # active endpoint so recovering endpoint B (even when endpoint A was a failed
            # candidate in B's receipt) can never mask an unresolved failure on endpoint A.
            if is_verified_resolution:
                if verified_ep:
                    resolved_endpoints.add(verified_ep)
                elif is_legacy_empty_resolution:
                    legacy_global_resolved = True
                continue
            if status == "rollback_failed":
                primary_ep = prev_ep or cand_ep
                if primary_ep:
                    if primary_ep not in resolved_endpoints:
                        return row
                elif not legacy_global_resolved:
                    return row
        return None

    def list_evidence_dirs(self) -> list[Path]:
        """Return existing evidence directories recorded across candidates."""
        rows = self._conn.execute(
            """
            SELECT evidence_dir FROM candidates
            WHERE evidence_dir != ''
            ORDER BY generation ASC, candidate_id ASC
            """
        ).fetchall()
        out: list[Path] = []
        for r in rows:
            p = Path(str(r["evidence_dir"]))
            if p.is_dir():
                out.append(p)
        return out

    def recent_candidates(
        self,
        limit: int = 8,
        *,
        exclude_candidate_id: str | None = None,
        completed_only: bool = True,
    ) -> list[dict[str, Any]]:
        """Return up to `limit` most recent candidates in chronological order (oldest -> newest)
        with normalized `changed_files` (`list[str]`) and `reason` for `StagnationDoctor`.
        """
        clauses: list[str] = []
        params: list[object] = []
        if exclude_candidate_id:
            clauses.append("candidate_id != ?")
            params.append(exclude_candidate_id)
        if completed_only:
            clauses.append("status != ?")
            params.append(CandidateStatus.PROPOSED.value)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        rows = self._conn.execute(
            f"""
            SELECT * FROM candidates
            {where_sql}
            ORDER BY generation DESC, rowid DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
        normalized: list[dict[str, Any]] = []
        for row in reversed(rows):
            item = dict(row)
            raw_files = item.get("changed_files")
            if isinstance(raw_files, str):
                try:
                    parsed = json.loads(raw_files)
                    item["changed_files"] = (
                        [str(x) for x in parsed if str(x).strip()]
                        if isinstance(parsed, list)
                        else []
                    )
                except ValueError:
                    item["changed_files"] = [
                        x.strip() for x in raw_files.split(",") if x.strip()
                    ]
            if not item.get("reason"):
                item["reason"] = str(item.get("failure_reason") or "")
            normalized.append(item)
        return normalized

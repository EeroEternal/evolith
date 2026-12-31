from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from evolith.core.envelope import EnvelopeFailureLog, EnvelopeGap
from evolith.core.stepping_stones import SteppingStonesArchive
from evolith.models import EvolutionPlane
from evolith.xengine.archive import _candidates, _telemetry
from evolith.xengine.archive._helpers import (
    _EXCEPTION_KEYWORDS,
    _EXTRA_COLUMNS,
    _NOISE_TAIL_TOKENS,
    _ROOT_CAUSE_KEYWORDS,
    _is_noise_tail_line,
    _summarize_failure_reason,
    compute_patch_stack_hash,
    is_evalith_origin,
    read_research_history,
)
from evolith.xengine.self_host_rollout import SelfHostRolloutReceipt
from evolith.xengine.self_host_traffic import RequestCost
from evolith.xengine.shadow_calibration import ProposerSessionAttestation
from evolith.xengine.task import CandidateStatus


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
                self._conn.execute(f"ALTER TABLE candidates ADD COLUMN {col_name} {col_ddl}")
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
        self._conn.execute("CREATE INDEX IF NOT EXISTS forecast_scope ON research_forecasts(scope)")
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

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> XEngineArchive:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _log_event(
        self,
        candidate_id: str,
        event_type: str,
        *,
        stage: str = "",
        status: str = "",
        detail: str = "",
    ) -> None:
        return _candidates._log_event(
            self, candidate_id, event_type, stage=stage, status=status, detail=detail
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
        return _candidates.record_event(
            self, candidate_id, event_type, stage=stage, status=status, detail=detail
        )

    def list_events(self, candidate_id: str | None = None) -> list[dict[str, Any]]:
        return _candidates.list_events(self, candidate_id)

    def record_forecast(self, candidate_id: str, scope: str, plan: dict) -> None:
        return _candidates.record_forecast(self, candidate_id, scope, plan)

    def research_history(self, scope: str, limit: int = 32) -> list[dict]:
        return _candidates.research_history(self, scope, limit)

    def list_accepted_for_primitive(self, primitive_id: str) -> list[dict[str, Any]]:
        return _candidates.list_accepted_for_primitive(self, primitive_id)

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
        return _candidates.register_attempt(
            self,
            candidate_id,
            generation,
            parent_id,
            evidence_dir,
            origin=origin,
            gate_contract_sha256=gate_contract_sha256,
        )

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
        return _candidates.start_candidate(
            self,
            candidate_id,
            generation,
            parent_id,
            patch,
            source_hash,
            plane=plane,
            niche_key=niche_key,
            changed_lines=changed_lines,
            changed_files=changed_files,
            hypothesis=hypothesis,
            patch_summary=patch_summary,
            evidence_dir=evidence_dir,
            baseline_hash=baseline_hash,
            upstream_sha=upstream_sha,
            origin=origin,
            frozen_run_sha256=frozen_run_sha256,
            gate_contract_sha256=gate_contract_sha256,
            repair_of=repair_of,
            composition_key=composition_key,
            primitive_id=primitive_id,
            proposer_backend=proposer_backend,
            proposer_attestation=proposer_attestation,
            target_segment=target_segment,
            expected_cut_us=expected_cut_us,
            theoretical_floor_us=theoretical_floor_us,
        )

    def update_stage(
        self,
        candidate_id: str,
        stage: str,
        *,
        screen_gain: float | None = None,
        metric_delta: str | None = None,
    ) -> None:
        return _candidates.update_stage(
            self, candidate_id, stage, screen_gain=screen_gain, metric_delta=metric_delta
        )

    def _sync_stepping_stone(self, candidate_id: str) -> None:
        return _candidates._sync_stepping_stone(self, candidate_id)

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
        return _candidates.finish_candidate(
            self,
            candidate_id,
            status,
            evidence_dir,
            failure_reason,
            geomean_gain=geomean_gain,
            net_gate_ratio=net_gate_ratio,
            metric_delta=metric_delta,
            gpu_hours=gpu_hours,
        )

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
        return _candidates.accept_candidate(
            self,
            candidate_id,
            evidence_dir,
            geomean_gain,
            net_gate_ratio=net_gate_ratio,
            metric_delta=metric_delta,
            gpu_hours=gpu_hours,
            gate_contract_json=gate_contract_json,
        )

    def get_candidate(self, candidate_id: str) -> dict[str, Any]:
        return _candidates.get_candidate(self, candidate_id)

    def accepted_patches(self, upstream_sha: str | None = None) -> list[bytes]:
        return _candidates.accepted_patches(self, upstream_sha)

    def current_parent(self, upstream_sha: str | None = None) -> str | None:
        return _candidates.current_parent(self, upstream_sha)

    def next_generation(self) -> int:
        return _candidates.next_generation(self)

    def list_candidates(self) -> list[dict[str, Any]]:
        return _candidates.list_candidates(self)

    def tree_candidates(self) -> list[dict[str, Any]]:
        return _candidates.tree_candidates(self)

    def set_tree_lineage(
        self,
        candidate_id: str,
        *,
        origin: str,
        repair_of: str = "",
        composition_key: str = "",
        upstream_sha: str = "",
    ) -> None:
        return _candidates.set_tree_lineage(
            self,
            candidate_id,
            origin=origin,
            repair_of=repair_of,
            composition_key=composition_key,
            upstream_sha=upstream_sha,
        )

    def attempted_composition_keys(
        self, *, upstream_sha: str = "", parent_id: str | None = None
    ) -> set[str]:
        return _candidates.attempted_composition_keys(
            self, upstream_sha=upstream_sha, parent_id=parent_id
        )

    def repair_attempt_counts(
        self,
        *,
        upstream_sha: str = "",
        parent_id: str | None = None,
        exclude_candidate_id: str | None = None,
    ) -> dict[str, int]:
        return _candidates.repair_attempt_counts(
            self,
            upstream_sha=upstream_sha,
            parent_id=parent_id,
            exclude_candidate_id=exclude_candidate_id,
        )

    def evidence_dir(self, candidate_id: str) -> str:
        return _candidates.evidence_dir(self, candidate_id)

    def compressed_lineage_memory(
        self,
        limit: int = 8,
        *,
        for_proposer: bool = False,
        hidden_tier_labels: set[str] | frozenset[str] = frozenset(),
        exclude_candidate_id: str | None = None,
    ) -> str:
        return _candidates.compressed_lineage_memory(
            self,
            limit,
            for_proposer=for_proposer,
            hidden_tier_labels=hidden_tier_labels,
            exclude_candidate_id=exclude_candidate_id,
        )

    @staticmethod
    def _local_rejection_signature(reason: str) -> str | None:
        return _candidates._local_rejection_signature(reason)

    def blocked_niches(
        self,
        strike_limit: int = 2,
        parent_id: str | None = None,
        exclude_candidate_id: str | None = None,
        *,
        upstream_sha: str = "",
    ) -> dict[str, list[str]]:
        return _candidates.blocked_niches(
            self, strike_limit, parent_id, exclude_candidate_id, upstream_sha=upstream_sha
        )

    def record_envelope_gap(self, gap: EnvelopeGap) -> EnvelopeGap:
        return _candidates.record_envelope_gap(self, gap)

    def list_envelope_gaps(self) -> list[EnvelopeGap]:
        return _candidates.list_envelope_gaps(self)

    def record_manual_override(
        self,
        *,
        new_sha: str,
        reason: str,
        active_gate_config: dict[str, Any],
        previous_sha: str = "",
        candidate_id: str = "",
    ) -> dict[str, Any]:
        return _telemetry.record_manual_override(
            self,
            new_sha=new_sha,
            reason=reason,
            active_gate_config=active_gate_config,
            previous_sha=previous_sha,
            candidate_id=candidate_id,
        )

    def list_baseline_overrides(self) -> list[dict[str, Any]]:
        return _telemetry.list_baseline_overrides(self)

    def verify_baseline_lineage(self, upstream_sha: str) -> tuple[bool, str]:
        return _telemetry.verify_baseline_lineage(self, upstream_sha)

    def origin_stats(self) -> dict[str, Any]:
        return _telemetry.origin_stats(self)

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
        return _telemetry.record_incumbent(
            self,
            upstream_sha=upstream_sha,
            patch_stack_hash=patch_stack_hash,
            gate_contract_sha256=gate_contract_sha256,
            gate_contract_json=gate_contract_json,
            candidate_id=candidate_id,
            event_kind=event_kind,
            is_anchor=is_anchor,
            verified_vs_previous=verified_vs_previous,
            geomean_gain_vs_previous=geomean_gain_vs_previous,
            note=note,
        )

    def ensure_initial_anchor(
        self, *, upstream_sha: str, gate_contract_sha256: str = "", gate_contract_json: str = ""
    ) -> dict[str, Any]:
        return _telemetry.ensure_initial_anchor(
            self,
            upstream_sha=upstream_sha,
            gate_contract_sha256=gate_contract_sha256,
            gate_contract_json=gate_contract_json,
        )

    def current_incumbent(self) -> dict[str, Any] | None:
        return _telemetry.current_incumbent(self)

    def anchor_incumbent(self) -> dict[str, Any] | None:
        return _telemetry.anchor_incumbent(self)

    def list_incumbents(self) -> list[dict[str, Any]]:
        return _telemetry.list_incumbents(self)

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
        return _telemetry.record_rebase(
            self,
            new_upstream_sha=new_upstream_sha,
            gate_contract_sha256=gate_contract_sha256,
            gate_contract_json=gate_contract_json,
            verified_non_regression=verified_non_regression,
            rebase_geomean_gain=rebase_geomean_gain,
            new_patches=new_patches,
            note=note,
        )

    def record_anchor_check(
        self, *, incumbent_id: int, measured_gain_vs_anchor: float, passed: bool, detail: str = ""
    ) -> dict[str, Any]:
        return _telemetry.record_anchor_check(
            self,
            incumbent_id=incumbent_id,
            measured_gain_vs_anchor=measured_gain_vs_anchor,
            passed=passed,
            detail=detail,
        )

    def list_anchor_checks(self) -> list[dict[str, Any]]:
        return _telemetry.list_anchor_checks(self)

    def screening_calibration_stats(self) -> dict[str, Any]:
        return _telemetry.screening_calibration_stats(self)

    def record_fact_injections(self, fact_ids: list[str] | tuple[str, ...]) -> None:
        return _telemetry.record_fact_injections(self, fact_ids)

    def record_fact_accepted_outcomes(self, fact_ids: list[str] | tuple[str, ...]) -> None:
        return _telemetry.record_fact_accepted_outcomes(self, fact_ids)

    def record_guard_blocks(self, rule_ids: list[str] | tuple[str, ...]) -> None:
        return _telemetry.record_guard_blocks(self, rule_ids)

    def list_knowledge_roi(self, *, min_injections_for_dead: int = 20) -> dict[str, Any]:
        return _telemetry.list_knowledge_roi(self, min_injections_for_dead=min_injections_for_dead)

    def list_proposer_backends(self) -> list[str]:
        return _telemetry.list_proposer_backends(self)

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
        return _telemetry.record_proposer_session(
            self,
            attestation,
            candidate_id=candidate_id,
            generation=generation,
            role=role,
            outcome=outcome,
            error=error,
            traffic_scope=traffic_scope,
        )

    def traffic_history(self, scope: str, generation: int) -> list[RequestCost]:
        return _telemetry.traffic_history(self, scope, generation)

    def list_proposer_sessions(self) -> list[dict[str, Any]]:
        return _telemetry.list_proposer_sessions(self)

    def list_proposer_attestations(
        self, *, include_legacy_unknown: bool = True
    ) -> list[ProposerSessionAttestation]:
        return _telemetry.list_proposer_attestations(
            self, include_legacy_unknown=include_legacy_unknown
        )

    def record_self_host_rollout(self, receipt: SelfHostRolloutReceipt) -> int:
        return _telemetry.record_self_host_rollout(self, receipt)

    def list_self_host_rollouts(self) -> list[dict[str, Any]]:
        return _telemetry.list_self_host_rollouts(self)

    def latest_unresolved_rollout_failure(self, api_base: str = "") -> dict[str, Any] | None:
        return _telemetry.latest_unresolved_rollout_failure(self, api_base)

    def list_evidence_dirs(self) -> list[Path]:
        return _telemetry.list_evidence_dirs(self)

    def recent_candidates(
        self,
        limit: int = 8,
        *,
        exclude_candidate_id: str | None = None,
        completed_only: bool = True,
    ) -> list[dict[str, Any]]:
        return _telemetry.recent_candidates(
            self, limit, exclude_candidate_id=exclude_candidate_id, completed_only=completed_only
        )


__all__ = [
    "_EXTRA_COLUMNS",
    "compute_patch_stack_hash",
    "_NOISE_TAIL_TOKENS",
    "_EXCEPTION_KEYWORDS",
    "_ROOT_CAUSE_KEYWORDS",
    "_is_noise_tail_line",
    "_summarize_failure_reason",
    "read_research_history",
    "is_evalith_origin",
    "XEngineArchive",
]

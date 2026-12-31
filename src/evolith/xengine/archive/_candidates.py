from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from evolith.core.envelope import EnvelopeGap
from evolith.models import EvolutionPlane, LineageNode
from evolith.xengine.archive._helpers import (
    _summarize_failure_reason,
    compute_patch_stack_hash,
    is_evalith_origin,
    read_research_history,
)
from evolith.xengine.research import failure_lesson
from evolith.xengine.shadow_calibration import ProposerSessionAttestation
from evolith.xengine.task import CandidateStatus

if TYPE_CHECKING:
    from evolith.xengine.archive import XEngineArchive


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


def list_events(self: XEngineArchive, candidate_id: str | None = None) -> list[dict[str, Any]]:
    if candidate_id is not None:
        rows = self._conn.execute(
            "SELECT * FROM candidate_events WHERE candidate_id = ? ORDER BY event_id ASC",
            (candidate_id,),
        ).fetchall()
    else:
        rows = self._conn.execute("SELECT * FROM candidate_events ORDER BY event_id ASC").fetchall()
    return [dict(row) for row in rows]


def record_forecast(self: XEngineArchive, candidate_id: str, scope: str, plan: dict) -> None:
    with self._conn:
        self._conn.execute(
            "INSERT INTO research_forecasts(candidate_id,scope,plan) VALUES (?,?,?)",
            (candidate_id, scope, json.dumps(plan, allow_nan=False)),
        )


def research_history(self: XEngineArchive, scope: str, limit: int = 32) -> list[dict]:
    return read_research_history(self._conn, scope, limit)


def list_accepted_for_primitive(self: XEngineArchive, primitive_id: str) -> list[dict[str, Any]]:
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
    att_inst = proposer_attestation.engine_instance_id if proposer_attestation is not None else ""
    att_verified = (
        1
        if (proposer_attestation is not None and proposer_attestation.is_verified_self_hosted)
        else 0
    )
    att_comp_toks = (
        proposer_attestation.completion_tokens if proposer_attestation is not None else 0
    )
    att_prompt_toks = proposer_attestation.prompt_tokens if proposer_attestation is not None else 0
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


def _sync_stepping_stone(self: XEngineArchive, candidate_id: str) -> None:
    row = self._conn.execute(
        "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    if row is None:
        return
    status = CandidateStatus(str(row["status"]))
    gain = float(row["geomean_gain"] or row["screen_gain"] or 0.0)
    speedup = (
        max(0.0, 1.0 + gain)
        if status
        in (
            CandidateStatus.ACCEPTED,
            CandidateStatus.VERIFY_REJECTED,
            CandidateStatus.SCREEN_REJECTED,
        )
        else 0.0
    )
    plane_raw = str(row["plane"] or EvolutionPlane.L2_SCHEDULER.value)
    try:
        plane = EvolutionPlane(plane_raw)
    except ValueError:
        plane = EvolutionPlane.L2_SCHEDULER

    patch_bytes = bytes(row["patch"] or b"")
    patch_text = patch_bytes.decode("utf-8", errors="replace")[:4000]
    is_accepted = status == CandidateStatus.ACCEPTED
    is_stepping = status == CandidateStatus.VERIFY_REJECTED and gain > 0.005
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
    compact_reason = _summarize_failure_reason(failure_reason) if failure_reason.strip() else ""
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
    if (
        status not in (CandidateStatus.PROPOSED, CandidateStatus.ACCEPTED)
        and self._conn.execute(
            "SELECT 1 FROM research_forecasts WHERE candidate_id=?", (candidate_id,)
        ).fetchone()
    ):
        self._log_event(
            candidate_id,
            "retry_condition",
            status=status.value,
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


def get_candidate(self: XEngineArchive, candidate_id: str) -> dict[str, Any]:
    row = self._conn.execute(
        "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
    ).fetchone()
    if row is None:
        raise KeyError(candidate_id)
    return dict(row)


def accepted_patches(self: XEngineArchive, upstream_sha: str | None = None) -> list[bytes]:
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


def current_parent(self: XEngineArchive, upstream_sha: str | None = None) -> str | None:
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


def next_generation(self: XEngineArchive) -> int:
    row = self._conn.execute(
        "SELECT COALESCE(MAX(generation), 0) + 1 AS next_generation FROM candidates"
    ).fetchone()
    assert row is not None
    return int(row["next_generation"])


def list_candidates(self: XEngineArchive) -> list[dict[str, Any]]:
    rows = self._conn.execute(
        "SELECT * FROM candidates ORDER BY generation ASC, candidate_id ASC"
    ).fetchall()
    return [dict(row) for row in rows]


def tree_candidates(self: XEngineArchive) -> list[dict[str, Any]]:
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


def evidence_dir(self: XEngineArchive, candidate_id: str) -> str:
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
        str(row["candidate_id"])
        for row in candidates
        if for_proposer and is_evalith_origin(row.get("origin"))
    }
    nodes = [
        n
        for n in self.stepping_stones.list_nodes(target_name="xengine_deepseek_v41")
        if n.node_id not in independent
        and not (exclude_candidate_id and n.node_id == exclude_candidate_id)
    ][-limit:]
    synced_ids = {n.node_id for n in nodes}
    lines = [n.to_compressed_4tuple() for n in nodes]
    for row in candidates[-limit:]:
        cid = str(row["candidate_id"])
        if (
            cid in independent
            or cid in synced_ids
            or (exclude_candidate_id and cid == exclude_candidate_id)
        ):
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


def _local_rejection_signature(reason: str) -> str | None:
    """Normalize a ``local_rejected`` reason into a repeatable-failure signature.

    Returns ``None`` for cascading Premise 2-strike self-rejections so they do not
    double-count against the underlying niche.
    """
    cleaned = " ".join(reason.split()).strip()
    if not cleaned or "Premise 2-strike circuit breaker" in cleaned:
        return None
    m_formal = re.search(r"Formal verification REJECTED:\s*([A-Z0-9_]+)", cleaned)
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
    *,
    upstream_sha: str = "",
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


def record_envelope_gap(self: XEngineArchive, gap: EnvelopeGap) -> EnvelopeGap:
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


def list_envelope_gaps(self: XEngineArchive) -> list[EnvelopeGap]:
    return self.envelope_log.list_gaps()

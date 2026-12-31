from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from evolith.xengine.archive._helpers import (
    compute_patch_stack_hash,
)
from evolith.xengine.self_host_rollout import SelfHostRolloutReceipt
from evolith.xengine.self_host_traffic import WINDOW, RequestCost
from evolith.xengine.shadow_calibration import ProposerSessionAttestation
from evolith.xengine.task import CandidateStatus

if TYPE_CHECKING:
    from evolith.xengine.archive import XEngineArchive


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


def list_baseline_overrides(self: XEngineArchive) -> list[dict[str, Any]]:
    rows = self._conn.execute(
        "SELECT * FROM baseline_overrides ORDER BY override_id ASC"
    ).fetchall()
    return [dict(row) for row in rows]


def verify_baseline_lineage(self: XEngineArchive, upstream_sha: str) -> tuple[bool, str]:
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


def origin_stats(self: XEngineArchive) -> dict[str, Any]:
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


def current_incumbent(self: XEngineArchive) -> dict[str, Any] | None:
    row = self._conn.execute(
        "SELECT * FROM incumbents ORDER BY incumbent_id DESC LIMIT 1"
    ).fetchone()
    return None if row is None else dict(row)


def anchor_incumbent(self: XEngineArchive) -> dict[str, Any] | None:
    row = self._conn.execute(
        "SELECT * FROM incumbents WHERE is_anchor = 1 ORDER BY incumbent_id ASC LIMIT 1"
    ).fetchone()
    return None if row is None else dict(row)


def list_incumbents(self: XEngineArchive) -> list[dict[str, Any]]:
    rows = self._conn.execute("SELECT * FROM incumbents ORDER BY incumbent_id ASC").fetchall()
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


def list_anchor_checks(self: XEngineArchive) -> list[dict[str, Any]]:
    rows = self._conn.execute("SELECT * FROM anchor_checks ORDER BY check_id ASC").fetchall()
    return [dict(row) for row in rows]


def screening_calibration_stats(self: XEngineArchive) -> dict[str, Any]:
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
        sum(screen_gains_verified) / len(screen_gains_verified) if screen_gains_verified else 0.0
    )
    mean_verify_gain = (
        sum(verify_gains_verified) / len(verify_gains_verified) if verify_gains_verified else 0.0
    )
    mean_decay = (sum(decays) / len(decays)) if decays else 0.0
    gain_per_gpu_hr = total_accepted_gain / total_gpu_hours if total_gpu_hours > 0.0 else None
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


def record_fact_injections(self: XEngineArchive, fact_ids: list[str] | tuple[str, ...]) -> None:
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


def record_fact_accepted_outcomes(self, fact_ids: list[str] | tuple[str, ...]) -> None:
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


def record_guard_blocks(self: XEngineArchive, rule_ids: list[str] | tuple[str, ...]) -> None:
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


def list_knowledge_roi(
    self: XEngineArchive, *, min_injections_for_dead: int = 20
) -> dict[str, Any]:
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


def list_proposer_backends(self: XEngineArchive) -> list[str]:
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


def traffic_history(self: XEngineArchive, scope: str, generation: int) -> list[RequestCost]:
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


def list_proposer_sessions(self: XEngineArchive) -> list[dict[str, Any]]:
    """Return raw append-only proposer session rows in chronological order."""
    rows = self._conn.execute("SELECT * FROM proposer_sessions ORDER BY session_id ASC").fetchall()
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


def record_self_host_rollout(self: XEngineArchive, receipt: SelfHostRolloutReceipt) -> int:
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


def list_self_host_rollouts(self: XEngineArchive) -> list[dict[str, Any]]:
    rows = self._conn.execute("SELECT * FROM self_host_rollouts ORDER BY rollout_id ASC").fetchall()
    return [dict(r) for r in rows]


def latest_unresolved_rollout_failure(
    self: XEngineArchive, api_base: str = ""
) -> dict[str, Any] | None:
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


def list_evidence_dirs(self: XEngineArchive) -> list[Path]:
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
                    [str(x) for x in parsed if str(x).strip()] if isinstance(parsed, list) else []
                )
            except ValueError:
                item["changed_files"] = [x.strip() for x in raw_files.split(",") if x.strip()]
        if not item.get("reason"):
            item["reason"] = str(item.get("failure_reason") or "")
        normalized.append(item)
    return normalized

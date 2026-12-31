"""Bridge connecting Evalith Receipt v1 judgments into Evolith XEngineArchive, Trajectory v1, & Drive sync."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from pydantic import BaseModel, Field

from evolith.core.evalith_receipt import (
    ApprovedIncumbent,
    CandidateArtifactIdentity,
    EvalithEnduranceCertificationV1,
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithVerdictStatus,
    EvalithVerdictV1,
    TrustedAdmissionPolicy,
    adjudicate_endurance_certification,
    adjudicate_evalith_receipt,
    extract_certified_artifact_fields,
)
from evolith.core.trajectory import (
    build_trajectory_record,
    save_trajectory_record,
)
from evolith.models import EvolutionPlane
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gdrive_sync import GDriveBenchmarkSync
from evolith.xengine.promotion import (
    archive_accepted_patch,
    export_patch,
)
from evolith.xengine.research import failure_lesson
from evolith.xengine.task import CandidateStatus

DEFAULT_EVOLITH_GDRIVE_FOLDER_ID = "1iKYeTEqklUeSbzb6sitYEpdDwwg1CO_0"


class EvalithArchiveIngestion(BaseModel):
    """Structured result of ingesting an Evalith Receipt v1 into Evolith lineage & Trajectory v1."""

    candidate_id: str
    verdict: EvalithVerdictV1
    archive_status: str
    evidence_dir: str
    receipt_path: str
    verdict_path: str
    trajectory_path: str = ""
    trajectory_ledger_path: str = ""
    scalar_reward: float = 0.0
    parent_candidate_id: str | None = None
    xengine_patch_path: str = ""
    auto_synced_branches: list[str] = Field(default_factory=list)
    auto_sync_warning: str = ""
    gdrive_folder_url: str = ""
    gdrive_synced_files: list[str] = Field(default_factory=list)
    gdrive_sync_warning: str = ""


def _extract_patch_stats(patch_bytes: bytes) -> tuple[int, list[str]]:
    if not patch_bytes:
        return 0, []
    text = patch_bytes.decode("utf-8", errors="replace")
    changed_lines = 0
    files: list[str] = []
    for line in text.splitlines():
        if line.startswith("+++ b/"):
            rel = line[len("+++ b/") :].strip()
            if rel and rel != "/dev/null" and rel not in files:
                files.append(rel)
        elif (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            changed_lines += 1
    return changed_lines, files


def ingest_evalith_receipt_into_archive(
    archive: XEngineArchive,
    candidate: EvalithReceiptV1,
    *,
    evidence_root: Path,
    incumbent: EvalithReceiptV1 | None = None,
    competitor: EvalithReceiptV1 | None = None,
    policy: EvalithRegressionPolicy | None = None,
    candidate_id: str | None = None,
    patch_bytes: bytes = b"",
    hypothesis: str = "",
    reasoning_trace: str = "",
    bottleneck_summary: str = "",
    file_contexts: dict[str, str] | None = None,
    parent_candidate_id: str | None = None,
    repair_of_failure: str = "",
    upstream_sha: str = "",
    plane: EvolutionPlane = EvolutionPlane.L1_KERNEL,
    auto_sync_engines: bool | None = None,
    xengine_repo: Path | None = None,
    trajectory_ledger_path: Path | None = None,
    sync_gdrive: bool = False,
    gdrive_folder_id: str | None = None,
    gdrive_campaign_folder: str = "evolith_evalith_trajectories",
    gdrive_syncer: GDriveBenchmarkSync | None = None,
) -> EvalithArchiveIngestion:
    """Adjudicate ReceiptV1, archive lineage/TrajectoryV1, and optionally promote to XEngine & Drive."""
    verdict = adjudicate_evalith_receipt(
        candidate,
        incumbent=incumbent,
        competitor=competitor,
        policy=policy,
    )

    verdict = _require_xengine(verdict, candidate.fingerprint.engine)
    if verdict.status == EvalithVerdictStatus.ACCEPTED and incumbent is None:
        verdict = EvalithVerdictV1(
            status=EvalithVerdictStatus.INCONCLUSIVE,
            gates_passed=verdict.gates_passed,
            reasons=["Promotion requires an incumbent receipt for comparison."],
        )
    cid = candidate_id or f"evalith-{candidate.run_id}"
    ev_dir = (evidence_root / cid).resolve()
    ev_dir.mkdir(parents=True, exist_ok=True)

    cand_receipt_path = ev_dir / "candidate.evalith.receipt.v1.json"
    verdict_path = ev_dir / "verdict.evalith.v1.json"
    cand_receipt_path.write_text(candidate.model_dump_json(indent=2) + "\n", encoding="utf-8")
    verdict_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")
    if incumbent is not None:
        (ev_dir / "incumbent.evalith.receipt.v1.json").write_text(
            incumbent.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    if competitor is not None:
        (ev_dir / "competitor.evalith.receipt.v1.json").write_text(
            competitor.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    changed_lines, changed_files = _extract_patch_stats(patch_bytes)
    source_hash = hashlib.sha256(
        patch_bytes if patch_bytes else candidate.model_dump_json().encode("utf-8")
    ).hexdigest()[:16]
    fp = candidate.fingerprint
    niche_key = f"(plane={plane.value},hw={fp.hardware},tp={fp.tp_size},model={fp.model})"
    resolved_parent = (
        parent_candidate_id
        if parent_candidate_id is not None
        else archive.current_parent(upstream_sha=upstream_sha or fp.version)
    )
    generation = archive.next_generation()
    gate_sha = candidate.contract_sha256()

    archive.start_candidate(
        candidate_id=cid,
        generation=generation,
        parent_id=resolved_parent,
        patch=patch_bytes,
        source_hash=source_hash,
        plane=plane,
        niche_key=niche_key,
        changed_lines=changed_lines,
        changed_files=changed_files,
        hypothesis=hypothesis
        or f"Evalith verified {fp.engine} {fp.version} ({candidate.suite_id})",
        patch_summary=f"{fp.engine} {fp.version} | {candidate.suite_id} | {verdict.metric_delta_summary()}",
        evidence_dir=str(ev_dir),
        upstream_sha=upstream_sha or fp.version,
        origin="evalith",
        gate_contract_sha256=gate_sha,
    )

    xengine_patch_path = ""
    auto_synced_branches: list[str] = []
    auto_sync_warning = ""
    attempted_patch_path: Path | None = None

    if verdict.status == EvalithVerdictStatus.ACCEPTED:
        archive.accept_candidate(
            cid,
            str(ev_dir),
            verdict.geomean_gain,
            net_gate_ratio=1.0,
            metric_delta=verdict.metric_delta_summary(),
            gate_contract_json=candidate.model_dump_json(),
        )
        archive_status = CandidateStatus.ACCEPTED.value

        if patch_bytes:
            configured = os.environ.get("EVOLITH_XENGINE_REPO", "").strip()
            resolved_xengine = xengine_repo or (
                Path(configured).expanduser() if configured else None
            )
            receipt_bundle = export_patch(
                candidate_id=cid,
                patch=patch_bytes,
                evidence_dir=ev_dir,
                source_root=resolved_xengine,
            )
            xengine_patch_path = receipt_bundle.xengine_patch_path

            should_sync = (
                auto_sync_engines
                if auto_sync_engines is not None
                else os.environ.get("EVOLITH_AUTO_SYNC_ENGINES", "1") != "0"
            )
            if should_sync:
                if resolved_xengine is not None:
                    sync_res = archive_accepted_patch(
                        archive=archive,
                        candidate_id=cid,
                        patch=patch_bytes,
                        xengine_repo=resolved_xengine,
                        evidence_dir=ev_dir,
                    )
                    if sync_res.synced:
                        auto_synced_branches.append(f"XEngine:{sync_res.branch_name}")
                    elif sync_res.error:
                        auto_sync_warning = sync_res.error
    else:
        archive.finish_candidate(
            cid,
            CandidateStatus.VERIFY_REJECTED,
            str(ev_dir),
            verdict.failure_summary(),
            geomean_gain=verdict.geomean_gain,
            net_gate_ratio=0.0 if not verdict.gates_passed else 1.0,
            metric_delta=verdict.metric_delta_summary(),
        )
        archive_status = CandidateStatus.VERIFY_REJECTED.value
        if patch_bytes:
            attempted_patch_path = ev_dir / "attempted.xengine.patch"
            attempted_patch_path.write_bytes(patch_bytes)

    # Always bind (State, Action, Receipt/Verdict, Parent) into trajectory.v1.json + trajectories.jsonl.
    resolved_ledger = trajectory_ledger_path or (evidence_root.resolve() / "trajectories.jsonl")
    traj = build_trajectory_record(
        candidate_id=cid,
        receipt=candidate,
        verdict=verdict,
        patch_bytes=patch_bytes,
        changed_files=changed_files,
        changed_lines=changed_lines,
        hypothesis=hypothesis,
        reasoning_trace=reasoning_trace,
        bottleneck_summary=bottleneck_summary,
        file_contexts=file_contexts,
        upstream_sha=upstream_sha or fp.version,
        plane=plane.value,
        incumbent_run_id=incumbent.run_id if incumbent is not None else None,
        competitor_run_id=competitor.run_id if competitor is not None else None,
        parent_candidate_id=parent_candidate_id,
        repair_of_failure=repair_of_failure,
    )
    traj_path = save_trajectory_record(
        traj,
        ev_dir,
        ledger_path=resolved_ledger,
        enforce_privacy=True,
    )

    gdrive_folder_url = ""
    gdrive_synced_files: list[str] = []
    gdrive_sync_warning = ""
    if sync_gdrive or gdrive_syncer is not None:
        try:
            folder_id = (
                gdrive_folder_id
                or os.environ.get("EVOLITH_GDRIVE_FOLDER_ID", "").strip()
                or DEFAULT_EVOLITH_GDRIVE_FOLDER_ID
            )
            syncer = gdrive_syncer or GDriveBenchmarkSync(folder_id)
            patch_for_drive = (
                Path(xengine_patch_path) if xengine_patch_path else attempted_patch_path
            )
            rep = syncer.sync_candidate_evidence(
                candidate_id=cid,
                evidence_dir=ev_dir,
                campaign_folder_name=gdrive_campaign_folder,
                patch_path=patch_for_drive,
            )
            campaign_id = syncer.ensure_subfolder(gdrive_campaign_folder, syncer.root_folder_id)
            l_up, l_upd = syncer.sync_directory(
                Path("/nonexistent"),
                campaign_id,
                extra_files=(resolved_ledger,),
            )
            gdrive_folder_url = rep.folder_url
            gdrive_synced_files = sorted([*rep.uploaded_files, *rep.updated_files, *l_up, *l_upd])
        except Exception as exc:
            gdrive_sync_warning = str(exc)

    return EvalithArchiveIngestion(
        candidate_id=cid,
        verdict=verdict,
        archive_status=archive_status,
        evidence_dir=str(ev_dir),
        receipt_path=str(cand_receipt_path),
        verdict_path=str(verdict_path),
        trajectory_path=str(traj_path),
        trajectory_ledger_path=str(resolved_ledger),
        scalar_reward=traj.feedback.scalar_reward,
        parent_candidate_id=parent_candidate_id,
        xengine_patch_path=xengine_patch_path,
        auto_synced_branches=auto_synced_branches,
        auto_sync_warning=auto_sync_warning,
        gdrive_folder_url=gdrive_folder_url,
        gdrive_synced_files=gdrive_synced_files,
        gdrive_sync_warning=gdrive_sync_warning,
    )


def ingest_endurance_certification_into_archive(
    archive: XEngineArchive,
    certification: EvalithEnduranceCertificationV1,
    *,
    approved_incumbent: ApprovedIncumbent | None,
    evidence_root: Path,
    admission_policy: TrustedAdmissionPolicy | None = None,
    expected_candidate_version: str | None = None,
    candidate_artifact: CandidateArtifactIdentity | None = None,
    candidate_id: str | None = None,
    patch_bytes: bytes = b"",
    hypothesis: str = "",
    parent_candidate_id: str | None = None,
    upstream_sha: str = "",
    plane: EvolutionPlane = EvolutionPlane.L2_SCHEDULER,
    auto_sync_engines: bool | None = None,
    xengine_repo: Path | None = None,
) -> EvalithArchiveIngestion:
    """Adjudicate an `evalith.endurance_certification.v1` receipt and promote via canonical archive.

    Binds the tested candidate version, approved incumbent identity, independent admission policy,
    and cryptographic patch/artifact identity (`patch_sha256`) before allowing
    `archive.accept_candidate()` and XEngine patch export/sync. Preserves the lossless raw
    certification JSON so archived certificates reload with identical SHA256 digests.
    """
    verdict = adjudicate_endurance_certification(
        certification,
        approved_incumbent=approved_incumbent,
        admission_policy=admission_policy,
    )

    cand_fp = certification.candidate_fingerprint
    verdict = _require_xengine(verdict, cand_fp.engine if cand_fp else None)
    if (
        expected_candidate_version is not None
        and verdict.status == EvalithVerdictStatus.ACCEPTED
        and (cand_fp is None or cand_fp.version != expected_candidate_version)
    ):
        got_ver = cand_fp.version if cand_fp is not None else None
        verdict = EvalithVerdictV1(
            status=EvalithVerdictStatus.REJECTED,
            weighted_tps_gain_pct=verdict.weighted_tps_gain_pct,
            gates_passed=False,
            reasons=[
                f"candidate version mismatch: certified {got_ver!r} != "
                f"expected_candidate_version {expected_candidate_version!r}"
            ],
        )

    # P0-1: Bind submitted patch_bytes & CandidateArtifactIdentity to signed certification evidence.
    if verdict.status == EvalithVerdictStatus.ACCEPTED:
        signed_artifact = extract_certified_artifact_fields(certification)
        certified_patch_sha = signed_artifact.get("patch_sha256", "")
        if not patch_bytes:
            verdict = EvalithVerdictV1(
                status=EvalithVerdictStatus.INCONCLUSIVE,
                weighted_tps_gain_pct=verdict.weighted_tps_gain_pct,
                gates_passed=False,
                reasons=[
                    "patchless measurement archived for observation only: formal promotion "
                    "requires patch_bytes bound to a signed patch_sha256."
                ],
            )
        else:
            actual_patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            artifact_rejects: list[str] = []
            if not certified_patch_sha:
                verdict = EvalithVerdictV1(
                    status=EvalithVerdictStatus.INCONCLUSIVE,
                    weighted_tps_gain_pct=verdict.weighted_tps_gain_pct,
                    gates_passed=False,
                    reasons=[
                        "missing certified patch_sha256 in certification receipt: formal patch "
                        "promotion requires tested candidate artifact identity signed inside the "
                        "certification receipt."
                    ],
                )
            else:
                if certified_patch_sha != actual_patch_sha:
                    artifact_rejects.append(
                        f"candidate patch_sha256 mismatch: submitted patch {actual_patch_sha} != "
                        f"certified {certified_patch_sha}"
                    )
                if candidate_artifact is not None:
                    if candidate_artifact.patch_sha256 != actual_patch_sha:
                        artifact_rejects.append(
                            f"candidate_artifact.patch_sha256 mismatch: "
                            f"{candidate_artifact.patch_sha256} != {actual_patch_sha}"
                        )
                    if cand_fp is not None and candidate_artifact.engine != cand_fp.engine:
                        artifact_rejects.append(
                            f"candidate_artifact.engine mismatch: "
                            f"{candidate_artifact.engine!r} != {cand_fp.engine!r}"
                        )
                    for key in (
                        "upstream_commit",
                        "candidate_commit",
                        "source_tree_sha256",
                        "build_artifact_sha256",
                    ):
                        signed_val = signed_artifact.get(key)
                        prov_val = getattr(candidate_artifact, key, "")
                        if signed_val and prov_val and signed_val != prov_val:
                            artifact_rejects.append(
                                f"candidate_artifact.{key} mismatch: {prov_val!r} != {signed_val!r}"
                            )
                if artifact_rejects:
                    verdict = EvalithVerdictV1(
                        status=EvalithVerdictStatus.REJECTED,
                        weighted_tps_gain_pct=verdict.weighted_tps_gain_pct,
                        gates_passed=False,
                        reasons=artifact_rejects,
                    )

    cert_short = (certification.certification_sha256 or "nocert")[:12]
    cid = candidate_id or f"evalith-endurance-{cert_short}"
    ev_dir = (evidence_root / cid).resolve()
    ev_dir.mkdir(parents=True, exist_ok=True)

    # P0-2: Persist lossless canonical certification JSON so archive reloads verify bit-for-bit.
    raw_cert_json = certification.canonical_json()
    cert_path = ev_dir / "candidate.endurance_certification.v1.json"
    verdict_path = ev_dir / "verdict.evalith.v1.json"
    cert_path.write_text(raw_cert_json, encoding="utf-8")
    verdict_path.write_text(verdict.model_dump_json(indent=2) + "\n", encoding="utf-8")

    changed_lines, changed_files = _extract_patch_stats(patch_bytes)
    source_hash = hashlib.sha256(
        patch_bytes if patch_bytes else raw_cert_json.encode("utf-8")
    ).hexdigest()[:16]
    eng_label = cand_fp.engine if cand_fp is not None else "unknown"
    ver_label = cand_fp.version if cand_fp is not None else "unknown"
    hw_label = cand_fp.hardware if cand_fp is not None else "unknown"
    tp_label = cand_fp.tp_size if cand_fp is not None else 1
    model_label = cand_fp.model if cand_fp is not None else "unknown"
    niche_key = f"(plane={plane.value},hw={hw_label},tp={tp_label},model={model_label})"
    resolved_parent = (
        parent_candidate_id
        if parent_candidate_id is not None
        else archive.current_parent(upstream_sha=upstream_sha or ver_label)
    )
    generation = archive.next_generation()

    archive.start_candidate(
        candidate_id=cid,
        generation=generation,
        parent_id=resolved_parent,
        patch=patch_bytes,
        source_hash=source_hash,
        plane=plane,
        niche_key=niche_key,
        changed_lines=changed_lines,
        changed_files=changed_files,
        hypothesis=hypothesis or f"Evalith endurance certified {eng_label} {ver_label}",
        patch_summary=f"{eng_label} {ver_label} | endurance_cert | {verdict.metric_delta_summary()}",
        evidence_dir=str(ev_dir),
        upstream_sha=upstream_sha or ver_label,
        origin="evalith_endurance",
        gate_contract_sha256=certification.policy_sha256,
    )

    xengine_patch_path = ""
    auto_synced_branches: list[str] = []
    auto_sync_warning = ""

    if verdict.status == EvalithVerdictStatus.ACCEPTED:
        archive.accept_candidate(
            cid,
            str(ev_dir),
            verdict.geomean_gain,
            net_gate_ratio=1.0,
            metric_delta=verdict.metric_delta_summary(),
            gate_contract_json=raw_cert_json,
        )
        archive_status = CandidateStatus.ACCEPTED.value

        if patch_bytes:
            configured = os.environ.get("EVOLITH_XENGINE_REPO", "").strip()
            resolved_xengine = xengine_repo or (
                Path(configured).expanduser() if configured else None
            )
            receipt_bundle = export_patch(
                candidate_id=cid,
                patch=patch_bytes,
                evidence_dir=ev_dir,
                source_root=resolved_xengine,
            )
            xengine_patch_path = receipt_bundle.xengine_patch_path

            should_sync = (
                auto_sync_engines
                if auto_sync_engines is not None
                else os.environ.get("EVOLITH_AUTO_SYNC_ENGINES", "1") != "0"
            )
            if should_sync:
                if resolved_xengine is not None:
                    sync_res = archive_accepted_patch(
                        archive=archive,
                        candidate_id=cid,
                        patch=patch_bytes,
                        xengine_repo=resolved_xengine,
                        evidence_dir=ev_dir,
                    )
                    if sync_res.synced:
                        auto_synced_branches.append(f"XEngine:{sync_res.branch_name}")
                    elif sync_res.error:
                        auto_sync_warning = sync_res.error
    else:
        archive.finish_candidate(
            cid,
            CandidateStatus.VERIFY_REJECTED,
            str(ev_dir),
            verdict.failure_summary(),
            geomean_gain=verdict.geomean_gain,
            net_gate_ratio=0.0 if not verdict.gates_passed else 1.0,
            metric_delta=verdict.metric_delta_summary(),
        )
        archive_status = CandidateStatus.VERIFY_REJECTED.value
        if patch_bytes:
            (ev_dir / "attempted.xengine.patch").write_bytes(patch_bytes)

    return EvalithArchiveIngestion(
        candidate_id=cid,
        verdict=verdict,
        archive_status=archive_status,
        evidence_dir=str(ev_dir),
        receipt_path=str(cert_path),
        verdict_path=str(verdict_path),
        parent_candidate_id=parent_candidate_id,
        xengine_patch_path=xengine_patch_path,
        auto_synced_branches=auto_synced_branches,
        auto_sync_warning=auto_sync_warning,
    )


def _require_xengine(verdict: EvalithVerdictV1, engine: str | None) -> EvalithVerdictV1:
    if verdict.status == EvalithVerdictStatus.ACCEPTED and engine != "xengine":
        return EvalithVerdictV1(
            status=EvalithVerdictStatus.REJECTED,
            weighted_tps_gain_pct=verdict.weighted_tps_gain_pct,
            gates_passed=False,
            reasons=[
                f"XEngine promotion requires an xengine candidate fingerprint, got {engine!r}"
            ],
        )
    return verdict


def render_evalith_feedback_section(
    archive: XEngineArchive, *, upstream_sha: str, parent_id: str | None,
    limit: int = 4, max_chars: int = 1600,
) -> str:
    """Only expose bounded, classified feedback for the same incumbent."""
    if not upstream_sha or limit <= 0:
        return ""
    header = "[Independent Evalith Adjudication Feedback]\n"
    lines: list[str] = []
    used = len(header)
    for row in reversed(archive.list_candidates()):
        if (row.get("origin") != "evalith" or row.get("upstream_sha") != upstream_sha
                or (row.get("parent_id") or None) != parent_id):
            continue
        try:
            status = CandidateStatus(row.get("status"))
        except ValueError:
            continue
        if status == CandidateStatus.PROPOSED:
            continue
        cid = str(row.get("candidate_id") or "")
        if not re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", cid):
            continue
        bullet = f"- {cid} [{status.value}]"
        delta = str(row.get("metric_delta") or "")
        if re.fullmatch(r"(?:tps|geomean)=[+-][0-9]{1,5}\.[0-9]{2}%(?:, geomean=[+-][0-9]{1,5}\.[0-9]{2}%)?(?:, cold_jit=[0-9]+)?", delta):
            bullet += f" {delta}"
        if status != CandidateStatus.ACCEPTED:
            lesson = failure_lesson(status, str(row.get("failure_reason") or ""))
            bullet += f" {lesson['mechanism']}: {lesson['retry']}"
        if used + len(bullet) + 1 > max_chars:
            break
        lines.append(bullet)
        used += len(bullet) + 1
        if len(lines) == limit:
            break
    return header + "\n".join(reversed(lines)) if lines else ""

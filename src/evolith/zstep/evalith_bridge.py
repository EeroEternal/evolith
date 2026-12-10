"""Bridge connecting Evalith Receipt v1 judgments into Evolith ZStepArchive & dual-engine sync."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from pydantic import BaseModel, Field

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    EvalithRegressionPolicy,
    EvalithVerdictStatus,
    EvalithVerdictV1,
    adjudicate_evalith_receipt,
)
from evolith.models import EvolutionPlane
from evolith.zstep.archive import ZStepArchive
from evolith.zstep.dual_engine_sync import (
    export_dual_engine_patches,
    sync_accepted_patch_to_worktree_branches,
)
from evolith.zstep.task import CandidateStatus


class EvalithArchiveIngestion(BaseModel):
    """Structured result of ingesting an Evalith Receipt v1 into Evolith lineage."""

    candidate_id: str
    verdict: EvalithVerdictV1
    archive_status: str
    evidence_dir: str
    receipt_path: str
    verdict_path: str
    zstep_patch_path: str = ""
    xengine_patch_path: str = ""
    auto_synced_branches: list[str] = Field(default_factory=list)
    auto_sync_warning: str = ""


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
    archive: ZStepArchive,
    candidate: EvalithReceiptV1,
    *,
    evidence_root: Path,
    incumbent: EvalithReceiptV1 | None = None,
    competitor: EvalithReceiptV1 | None = None,
    policy: EvalithRegressionPolicy | None = None,
    candidate_id: str | None = None,
    patch_bytes: bytes = b"",
    hypothesis: str = "",
    upstream_sha: str = "",
    plane: EvolutionPlane = EvolutionPlane.L1_KERNEL,
    auto_sync_engines: bool | None = None,
    zstep_repo: Path | None = None,
    xengine_repo: Path | None = None,
) -> EvalithArchiveIngestion:
    """Adjudicate an Evalith ReceiptV1, archive lineage/evidence, and optionally sync dual engines."""
    verdict = adjudicate_evalith_receipt(
        candidate,
        incumbent=incumbent,
        competitor=competitor,
        policy=policy,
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
    parent_id = archive.current_parent(upstream_sha=upstream_sha or None)
    generation = archive.next_generation()
    gate_sha = candidate.contract_sha256()

    archive.start_candidate(
        candidate_id=cid,
        generation=generation,
        parent_id=parent_id,
        patch=patch_bytes,
        source_hash=source_hash,
        plane=plane,
        niche_key=niche_key,
        changed_lines=changed_lines,
        changed_files=changed_files,
        hypothesis=hypothesis or f"Evalith verified {fp.engine} {fp.version} ({candidate.suite_id})",
        patch_summary=f"{fp.engine} {fp.version} | {candidate.suite_id} | {verdict.metric_delta_summary()}",
        evidence_dir=str(ev_dir),
        upstream_sha=upstream_sha or fp.version,
        origin="evalith",
        gate_contract_sha256=gate_sha,
    )

    zstep_patch_path = ""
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
            gate_contract_json=candidate.model_dump_json(),
        )
        archive_status = CandidateStatus.ACCEPTED.value

        if patch_bytes:
            dual_receipt = export_dual_engine_patches(
                candidate_id=cid,
                zstep_patch=patch_bytes,
                evidence_dir=ev_dir,
            )
            zstep_patch_path = dual_receipt.zstep_patch_path
            xengine_patch_path = dual_receipt.xengine_patch_path

            should_sync = (
                auto_sync_engines
                if auto_sync_engines is not None
                else os.environ.get("EVOLITH_AUTO_SYNC_ENGINES", "1") != "0"
            )
            if should_sync and zstep_repo is not None:
                resolved_xengine = xengine_repo
                if resolved_xengine is None:
                    env_xe = os.environ.get("EVOLITH_XENGINE_REPO", "").strip()
                    if env_xe:
                        resolved_xengine = Path(env_xe).expanduser()
                    else:
                        sibling = zstep_repo.resolve().parent / "XEngine"
                        if (sibling / ".git").exists():
                            resolved_xengine = sibling
                if resolved_xengine is not None:
                    sync_res = sync_accepted_patch_to_worktree_branches(
                        candidate_id=cid,
                        zstep_patch=patch_bytes,
                        zstep_repo=zstep_repo,
                        xengine_repo=resolved_xengine,
                        evidence_dir=ev_dir,
                    )
                    if sync_res.synced:
                        auto_synced_branches.append(f"zstep:{sync_res.branch_name}")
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

    return EvalithArchiveIngestion(
        candidate_id=cid,
        verdict=verdict,
        archive_status=archive_status,
        evidence_dir=str(ev_dir),
        receipt_path=str(cand_receipt_path),
        verdict_path=str(verdict_path),
        zstep_patch_path=zstep_patch_path,
        xengine_patch_path=xengine_patch_path,
        auto_synced_branches=auto_synced_branches,
        auto_sync_warning=auto_sync_warning,
    )

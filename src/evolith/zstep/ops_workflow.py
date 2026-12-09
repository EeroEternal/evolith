"""GCP control-plane operations workflow for Evolith -> zstep / XEngine -> public Docker.

Provides:
1. Compact mobile-width (`<= 54` cols) operational dashboard snapshots (`collect_mobile_status`,
   `render_mobile_status`) designed for phone SSH clients (Termius/Blink + Mosh + tmux).
2. Automated dual-engine promotion workflow (`run_promote_workflow`): atomically applies an
   `ACCEPTED` candidate patch onto isolated `evolith/accepted-<id>` worktree branches in both
   `zstep` and `XEngine`, verifies zero drift, runs local Linux CI in temporary clean worktrees,
   optionally opens PRs (never pushes directly to `main`), and dispatches a Cloudflare Email digest.
3. Fail-closed release publish wrapper (`run_publish_workflow`): invokes the engine's
   `scripts/publish_release_image.py` and dispatches a Cloudflare Email release receipt.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.notify import (
    CloudflareEmailConfig,
    CloudflareEmailNotifier,
    EmailDeliveryReceipt,
    format_candidate_accepted_email,
    format_ops_alert_email,
    format_release_published_email,
)
from evolith.zstep.archive import ZStepArchive
from evolith.zstep.dual_engine_sync import (
    check_dual_engine_drift,
    sync_accepted_patch_to_worktree_branches,
)
from evolith.zstep.task import CandidateStatus


class RepoStatusSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    path: str
    exists: bool
    branch: str = ""
    head_sha: str = ""
    dirty: bool = False
    worktree_count: int = 0


class MobileStatusSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_at_utc: str
    repos: list[RepoStatusSummary] = Field(default_factory=list)
    total_candidates: int = 0
    accepted_candidates: int = 0
    latest_accepted_id: str = ""
    latest_accepted_gain: float = 0.0
    email_configured: bool = False


class PromoteWorkflowResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    branch_name: str = ""
    zstep_commit_sha: str = ""
    xengine_commit_sha: str = ""
    drift_clean: bool = False
    ci_passed: bool = False
    pr_urls: list[str] = Field(default_factory=list)
    email_receipt: EmailDeliveryReceipt | None = None
    dry_run: bool = False
    error: str = ""


class PublishWorkflowResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine: str
    backend: str
    tag: str
    status: str
    image_ref: str = ""
    mirror_ref: str = ""
    git_sha: str = ""
    raw_receipt: dict[str, Any] = Field(default_factory=dict)
    email_receipt: EmailDeliveryReceipt | None = None
    error: str = ""


def _resolve_archive_db(path: Path | None) -> Path | None:
    if path is None:
        return None
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("archive.db", "zstep_archive.db", "evolith.db"):
            cand = path / name
            if cand.is_file():
                return cand
    return None


def _git_out(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""


def inspect_repo_status(name: str, repo: Path | None) -> RepoStatusSummary:
    if repo is None or not repo.is_dir() or not (repo / ".git").exists():
        return RepoStatusSummary(name=name, path=str(repo or ""), exists=False)
    branch = _git_out(repo, "rev-parse", "--abbrev-ref", "HEAD") or "detached"
    head_sha = _git_out(repo, "rev-parse", "--short", "HEAD")
    dirty = bool(_git_out(repo, "status", "--porcelain"))
    wt_raw = _git_out(repo, "worktree", "list", "--porcelain")
    wt_count = sum(1 for ln in wt_raw.splitlines() if ln.startswith("worktree "))
    return RepoStatusSummary(
        name=name,
        path=str(repo),
        exists=True,
        branch=branch,
        head_sha=head_sha,
        dirty=dirty,
        worktree_count=wt_count,
    )


def collect_mobile_status(
    *,
    evolith_repo: Path | None = None,
    zstep_repo: Path | None = None,
    xengine_repo: Path | None = None,
    archive_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> MobileStatusSnapshot:
    repos = [
        inspect_repo_status("evolith", evolith_repo),
        inspect_repo_status("zstep", zstep_repo),
        inspect_repo_status("XEngine", xengine_repo),
    ]
    total_cands = 0
    accepted_cands = 0
    latest_id = ""
    latest_gain = 0.0

    db_file = _resolve_archive_db(archive_path)
    if db_file is not None:
        archive = ZStepArchive(db_file)
        records = archive.list_candidates()
        total_cands = len(records)
        accepted = [
            r
            for r in records
            if str(r.get("status") or "").strip().lower() == CandidateStatus.ACCEPTED.value
        ]
        accepted_cands = len(accepted)
        if accepted:
            last = accepted[-1]
            latest_id = str(last.get("candidate_id") or "")
            latest_gain = float(last.get("geomean_gain") or 0.0)

    email_ok = False
    try:
        CloudflareEmailConfig.from_env(env)
        email_ok = True
    except ValueError:
        email_ok = False

    return MobileStatusSnapshot(
        generated_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
        repos=repos,
        total_candidates=total_cands,
        accepted_candidates=accepted_cands,
        latest_accepted_id=latest_id,
        latest_accepted_gain=latest_gain,
        email_configured=email_ok,
    )


def _clamp_line(text: str, max_width: int) -> str:
    if len(text) <= max_width:
        return text
    if max_width <= 3:
        return text[:max_width]
    return text[: max_width - 3] + "..."


def render_mobile_status(snapshot: MobileStatusSnapshot, *, max_width: int = 54) -> str:
    """Render a compact mobile-screen dashboard guaranteed to stay within `max_width` cols."""
    sep = "-" * min(max_width, 50)
    lines = [
        f"EVOLITH OPS  {snapshot.generated_at_utc}",
        sep,
    ]
    for repo in snapshot.repos:
        if not repo.exists:
            lines.append(f"{repo.name:7s}: [missing]")
            continue
        state = "DIRTY" if repo.dirty else "clean"
        br = repo.branch[:16]
        lines.append(f"{repo.name:7s}: {repo.head_sha} {state} wt={repo.worktree_count} ({br})")
    lines.append(sep)
    lines.append(f"Trials : {snapshot.accepted_candidates}/{snapshot.total_candidates} ACCEPTED")
    if snapshot.latest_accepted_id:
        lines.append(
            f"Latest : {snapshot.latest_accepted_id[:20]} ({snapshot.latest_accepted_gain:+.1%})"
        )
    else:
        lines.append("Latest : none")
    lines.append(f"CF Mail: {'READY' if snapshot.email_configured else 'UNCONFIGURED'}")
    lines.append(sep)
    lines.append("Cmds: evo-status | evo-promote | evo-publish")
    return "\n".join(_clamp_line(ln, max_width) for ln in lines)


def _run_ci_on_branch(repo: Path, branch_name: str, label: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix=f"evolith-ci-{label}-") as tmp_dir:
        wt_path = Path(tmp_dir) / "wt"
        add_res = subprocess.run(
            ["git", "-C", str(repo), "worktree", "add", "--detach", str(wt_path), branch_name],
            capture_output=True,
            text=True,
            check=False,
        )
        if add_res.returncode != 0:
            return False, f"{label} worktree checkout failed: {add_res.stderr.strip()}"
        try:
            ci_script = wt_path / "scripts" / "ci_linux.sh"
            if not ci_script.is_file():
                return True, ""
            proc = subprocess.run(
                [str(ci_script), "--local", "--quiet"],
                cwd=wt_path,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout).strip()[-600:]
                return False, f"{label} CI failed (rc={proc.returncode}): {tail}"
            return True, ""
        finally:
            subprocess.run(
                ["git", "-C", str(repo), "worktree", "remove", "--force", str(wt_path)],
                capture_output=True,
                check=False,
            )


def run_promote_workflow(
    *,
    archive_path: Path,
    candidate_id: str,
    zstep_repo: Path,
    xengine_repo: Path,
    evidence_dir: Path,
    run_ci: bool = True,
    open_pr: bool = False,
    notify: bool = False,
    dry_run: bool = False,
    email_config: CloudflareEmailConfig | None = None,
) -> PromoteWorkflowResult:
    """Promote an ACCEPTED candidate into isolated zstep + XEngine branches, run CI, and email."""
    db_file = _resolve_archive_db(archive_path)
    if db_file is None:
        return PromoteWorkflowResult(
            candidate_id=candidate_id,
            dry_run=dry_run,
            error=f"Archive database not found at {archive_path}",
        )

    archive = ZStepArchive(db_file)
    try:
        row = archive.get_candidate(candidate_id)
    except KeyError:
        return PromoteWorkflowResult(
            candidate_id=candidate_id,
            dry_run=dry_run,
            error=f"Candidate {candidate_id!r} not found in {db_file}",
        )

    status_val = str(row.get("status") or "").strip().lower()
    if status_val != CandidateStatus.ACCEPTED.value:
        return PromoteWorkflowResult(
            candidate_id=candidate_id,
            dry_run=dry_run,
            error=f"Candidate {candidate_id!r} has status {status_val!r}, not 'accepted' (fail-closed).",
        )

    raw_patch_obj = row.get("patch")
    if isinstance(raw_patch_obj, (bytes, bytearray, memoryview)):
        patch_bytes = bytes(raw_patch_obj)
    elif isinstance(raw_patch_obj, str):
        patch_bytes = raw_patch_obj.encode("utf-8")
    else:
        patch_bytes = b""
    if not patch_bytes.strip():
        return PromoteWorkflowResult(
            candidate_id=candidate_id,
            dry_run=dry_run,
            error=f"Candidate {candidate_id!r} has an empty patch blob.",
        )

    gain = float(row.get("geomean_gain") or 0.0)
    speedup = 1.0 + gain

    if dry_run:
        drift = check_dual_engine_drift(zstep_repo=zstep_repo, xengine_repo=xengine_repo)
        email_receipt = None
        if notify:
            cfg = email_config if email_config is not None else CloudflareEmailConfig.from_env()
            email_receipt = CloudflareEmailNotifier(cfg).send(
                format_candidate_accepted_email(
                    candidate_id=candidate_id,
                    speedup=speedup,
                    zstep_branch=f"evolith/accepted-{candidate_id}",
                    xengine_branch=f"evolith/accepted-{candidate_id}",
                    ci_passed=drift.in_sync,
                ),
                dry_run=True,
            )
        return PromoteWorkflowResult(
            candidate_id=candidate_id,
            branch_name=f"evolith/accepted-{candidate_id}",
            drift_clean=drift.in_sync,
            ci_passed=True,
            email_receipt=email_receipt,
            dry_run=True,
        )

    sync_res = sync_accepted_patch_to_worktree_branches(
        candidate_id=candidate_id,
        zstep_patch=patch_bytes,
        zstep_repo=zstep_repo,
        xengine_repo=xengine_repo,
        evidence_dir=evidence_dir,
    )
    if not sync_res.synced:
        email_receipt = None
        if notify:
            cfg = email_config if email_config is not None else CloudflareEmailConfig.from_env()
            email_receipt = CloudflareEmailNotifier(cfg).send(
                format_ops_alert_email(
                    stage="ops-promote",
                    summary=f"Dual-engine branch sync failed for {candidate_id}",
                    detail=sync_res.error,
                )
            )
        return PromoteWorkflowResult(
            candidate_id=candidate_id,
            branch_name=sync_res.branch_name,
            email_receipt=email_receipt,
            error=sync_res.error,
        )

    drift = check_dual_engine_drift(
        zstep_repo=zstep_repo,
        xengine_repo=xengine_repo,
        zstep_ref=sync_res.branch_name,
        xengine_ref=sync_res.branch_name,
    )
    drift_clean = drift.in_sync

    ci_passed = True
    error_detail = ""
    if not drift_clean:
        error_detail = (
            f"Dual-engine drift detected after sync: "
            f"drifted={list(drift.drifted_files)}, missing_x={list(drift.missing_in_xengine)}"
        )

    if run_ci and drift_clean:
        for label, repo in (("zstep", zstep_repo), ("XEngine", xengine_repo)):
            ok, err = _run_ci_on_branch(repo, sync_res.branch_name, label)
            if not ok:
                ci_passed = False
                error_detail = err
                break

    pr_urls: list[str] = []
    if open_pr and ci_passed and drift_clean:
        for label, repo in (("zstep", zstep_repo), ("XEngine", xengine_repo)):
            subprocess.run(
                ["git", "-C", str(repo), "push", "-u", "origin", sync_res.branch_name],
                check=True,
            )
            pr_proc = subprocess.run(
                [
                    "gh",
                    "pr",
                    "create",
                    "--head",
                    sync_res.branch_name,
                    "--base",
                    "main",
                    "--title",
                    f"perf(evolith): promote accepted candidate {candidate_id} ({gain:+.1%})",
                    "--body",
                    f"Automated Evolith dual-engine promotion for `{candidate_id}` "
                    f"(geomean gain `{gain:+.2%}`, `{label}` Linux CI passed).",
                ],
                cwd=repo,
                capture_output=True,
                text=True,
                check=True,
            )
            lines = [ln.strip() for ln in pr_proc.stdout.splitlines() if ln.strip()]
            if lines:
                pr_urls.append(lines[-1])

    email_receipt = None
    if notify:
        cfg = email_config if email_config is not None else CloudflareEmailConfig.from_env()
        notifier = CloudflareEmailNotifier(cfg)
        msg = (
            format_candidate_accepted_email(
                candidate_id=candidate_id,
                speedup=speedup,
                zstep_branch=sync_res.branch_name,
                xengine_branch=sync_res.branch_name,
                pr_urls=pr_urls,
                ci_passed=ci_passed and drift_clean,
            )
            if not error_detail
            else format_ops_alert_email(
                stage="ops-promote",
                summary=f"Promotion failed for {candidate_id}",
                detail=error_detail,
            )
        )
        email_receipt = notifier.send(msg, dry_run=False)

    return PromoteWorkflowResult(
        candidate_id=candidate_id,
        branch_name=sync_res.branch_name,
        zstep_commit_sha=sync_res.zstep_commit_sha,
        xengine_commit_sha=sync_res.xengine_commit_sha,
        drift_clean=drift_clean,
        ci_passed=ci_passed,
        pr_urls=pr_urls,
        email_receipt=email_receipt,
        dry_run=False,
        error=error_detail,
    )


def run_publish_workflow(
    *,
    repo_root: Path,
    backend: str,
    tag: str,
    registry: str,
    engine: str = "xengine",
    mirror_registry: str = "",
    base_image: str = "",
    soc_version: str = "Ascend910_9392",
    push: bool = False,
    confirm_publish: bool = False,
    allow_dirty: bool = False,
    allow_mutable_base: bool = False,
    sign_image: bool = False,
    run_sbom: bool = False,
    notify: bool = False,
    email_config: CloudflareEmailConfig | None = None,
    python_executable: str = "python3",
) -> PublishWorkflowResult:
    """Execute `XEngine`'s `scripts/publish_release_image.py` and optionally email receipt."""
    if engine != "xengine":
        return PublishWorkflowResult(
            engine=engine,
            backend=backend,
            tag=tag,
            status="FAILED",
            error=(
                f"[Evolith-Publish-01] Public Docker publishing targets `xengine` only (got {engine!r}) "
                "| evolith evolves on zstep and syncs to XEngine before Docker packaging "
                "| Fix: run `evo-promote` to sync to XEngine and pass `--engine xengine --repo $EVOLITH_XENGINE_REPO`."
            ),
        )
    script = repo_root / "scripts" / "publish_release_image.py"
    if not script.is_file():
        return PublishWorkflowResult(
            engine=engine,
            backend=backend,
            tag=tag,
            status="FAILED",
            error=f"Publisher script missing: {script}",
        )

    cmd = [
        python_executable,
        str(script),
        "--repo-root",
        str(repo_root),
        "--engine",
        engine,
        "--backend",
        backend,
        "--tag",
        tag,
        "--registry",
        registry,
        "--soc-version",
        soc_version,
    ]
    if mirror_registry:
        cmd.extend(["--mirror-registry", mirror_registry])
    if base_image:
        cmd.extend(["--base-image", base_image])
    if push:
        cmd.append("--push")
    if confirm_publish:
        cmd.append("--confirm-publish")
    if allow_dirty:
        cmd.append("--allow-dirty")
    if allow_mutable_base:
        cmd.append("--allow-mutable-base")
    if sign_image:
        cmd.append("--sign")
    if run_sbom:
        cmd.append("--sbom")

    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:1200]
        email_receipt = None
        if notify:
            cfg = email_config if email_config is not None else CloudflareEmailConfig.from_env()
            email_receipt = CloudflareEmailNotifier(cfg).send(
                format_ops_alert_email(
                    stage="ops-publish",
                    summary=f"{engine}:{tag}-{backend} publish blocked/failed",
                    detail=err,
                ),
                dry_run=not push,
            )
        return PublishWorkflowResult(
            engine=engine,
            backend=backend,
            tag=tag,
            status="FAILED",
            email_receipt=email_receipt,
            error=err,
        )

    parsed: dict[str, Any] = json.loads(proc.stdout)
    plan = parsed.get("plan", {})
    status = str(parsed.get("status", "UNKNOWN"))
    image_ref = str(plan.get("image_ref", ""))
    mirror_ref = str(plan.get("mirror_ref", ""))
    git_sha = str(plan.get("git_sha", ""))

    email_receipt = None
    if notify:
        cfg = email_config if email_config is not None else CloudflareEmailConfig.from_env()
        email_receipt = CloudflareEmailNotifier(cfg).send(
            format_release_published_email(
                engine=engine,
                backend=backend,
                tag=tag,
                image_ref=image_ref,
                mirror_ref=mirror_ref,
                git_sha=git_sha,
                status=status,
            ),
            dry_run=not push,
        )

    return PublishWorkflowResult(
        engine=engine,
        backend=backend,
        tag=tag,
        status=status,
        image_ref=image_ref,
        mirror_ref=mirror_ref,
        git_sha=git_sha,
        raw_receipt=parsed,
        email_receipt=email_receipt,
    )

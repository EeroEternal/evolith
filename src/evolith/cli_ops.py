"""Mobile-friendly GCP operations & Cloudflare Email notification CLI commands."""

from __future__ import annotations

import json
import os
from pathlib import Path

from rich.console import Console
import typer

from evolith.core.notify import (
    CloudflareEmailConfig,
    CloudflareEmailNotifier,
    EmailMessage,
)
from evolith.zstep.ops_workflow import (
    collect_mobile_status,
    render_mobile_status,
    run_promote_workflow,
    run_publish_workflow,
)


def _opt_path(raw: str) -> Path | None:
    cleaned = raw.strip()
    return Path(cleaned).expanduser() if cleaned else None


def register_ops(app: typer.Typer, console: Console) -> None:
    @app.command("ops-status")
    def ops_status_cmd(
        evolith_repo: str = typer.Option(
            os.environ.get("EVOLITH_REPO", ""),
            help="Path to local evolith git repository.",
        ),
        zstep_repo: str = typer.Option(
            os.environ.get("EVOLITH_ZSTEP_REPO", ""),
            help="Path to local zstep git repository.",
        ),
        xengine_repo: str = typer.Option(
            os.environ.get("EVOLITH_XENGINE_REPO", ""),
            help="Path to local XEngine git repository.",
        ),
        archive_path: str = typer.Option(
            os.environ.get("EVOLITH_ARCHIVE_PATH", ""),
            help="Path to Evolith zstep archive SQLite DB or directory.",
        ),
        width: int = typer.Option(54, min=36, max=120, help="Max output column width (mobile default 54)."),
        as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON snapshot."),
    ) -> None:
        snap = collect_mobile_status(
            evolith_repo=_opt_path(evolith_repo),
            zstep_repo=_opt_path(zstep_repo),
            xengine_repo=_opt_path(xengine_repo),
            archive_path=_opt_path(archive_path),
        )
        if as_json:
            typer.echo(snap.model_dump_json(indent=2))
            return
        typer.echo(render_mobile_status(snap, max_width=width))

    @app.command("ops-notify-test")
    def ops_notify_test_cmd(
        subject: str = typer.Option("[Evolith] Cloudflare Email Smoke Test", help="Test email subject."),
        body: str = typer.Option(
            "Evolith GCP control-plane Cloudflare Email notification test succeeded.",
            help="Test email plain-text body.",
        ),
        dry_run: bool = typer.Option(False, "--dry-run", help="Validate config without sending HTTP request."),
    ) -> None:
        cfg = CloudflareEmailConfig.from_env()
        receipt = CloudflareEmailNotifier(cfg).send(
            EmailMessage(subject=subject, text=body),
            dry_run=dry_run,
        )
        typer.echo(receipt.model_dump_json(indent=2))
        if not dry_run and not receipt.delivered:
            raise typer.Exit(code=1)

    @app.command("ops-promote")
    def ops_promote_cmd(
        candidate_id: str = typer.Option(..., help="ACCEPTED Evolith candidate ID to promote."),
        archive_path: Path = typer.Option(..., help="Path to Evolith zstep archive DB or directory."),
        zstep_repo: Path = typer.Option(..., help="Path to local zstep repository."),
        xengine_repo: Path = typer.Option(..., help="Path to local XEngine repository."),
        evidence_dir: Path = typer.Option(
            Path("/opt/evolith-ops/state/promotions"),
            help="Directory for dual-engine sync receipts.",
        ),
        run_ci: bool = typer.Option(True, help="Run ./scripts/ci_linux.sh --local --quiet in both branches."),
        open_pr: bool = typer.Option(False, help="Push branches and open PRs via gh CLI."),
        notify: bool = typer.Option(False, help="Send summary via Cloudflare Email Service."),
        dry_run: bool = typer.Option(False, "--dry-run", help="Plan promotion without mutating repos or sending email."),
    ) -> None:
        result = run_promote_workflow(
            archive_path=archive_path,
            candidate_id=candidate_id,
            zstep_repo=zstep_repo,
            xengine_repo=xengine_repo,
            evidence_dir=evidence_dir,
            run_ci=run_ci,
            open_pr=open_pr,
            notify=notify,
            dry_run=dry_run,
        )
        console.print_json(result.model_dump_json())
        if result.error or (run_ci and not result.ci_passed) or not result.drift_clean:
            raise typer.Exit(code=1)

    @app.command("ops-publish")
    def ops_publish_cmd(
        repo: Path = typer.Option(
            Path(os.environ.get("EVOLITH_XENGINE_REPO", "/opt/evolith-ops/repos/XEngine")),
            help="Path to XEngine repository root (public Docker builds use XEngine).",
        ),
        engine: str = typer.Option("xengine", help="Public Docker image engine (must be xengine)."),
        backend: str = typer.Option(..., help="Public backend: sm120, ascend, or sail-overlay."),
        tag: str = typer.Option(..., help="Immutable semver release tag (e.g. v1.6.2)."),
        registry: str = typer.Option(
            os.environ.get("EVOLITH_PUBLIC_REGISTRY", "ghcr.io/eeroeternal"),
            help="Primary public OCI registry prefix.",
        ),
        mirror_registry: str = typer.Option(
            os.environ.get("EVOLITH_MIRROR_REGISTRY", ""),
            help="Optional secondary public registry mirror.",
        ),
        base_image: str = typer.Option("", help="Digest-pinned BASE_IMAGE (@sha256:...) for runtime images."),
        soc_version: str = typer.Option("Ascend910_9392", help="Ascend SoC for AOT build."),
        push: bool = typer.Option(False, "--push", help="Push image to public registry (requires --confirm-publish)."),
        confirm_publish: bool = typer.Option(False, "--confirm-publish", help="Explicit confirmation for public push."),
        allow_dirty: bool = typer.Option(False, "--allow-dirty", help="Allow dirty repo in dry-run."),
        allow_mutable_base: bool = typer.Option(False, "--allow-mutable-base", help="Allow unpinned base in dry-run."),
        sign: bool = typer.Option(False, "--sign", help="Sign pushed image with cosign."),
        sbom: bool = typer.Option(False, "--sbom", help="Generate SPDX SBOM with syft."),
        notify: bool = typer.Option(False, "--notify", help="Send release receipt via Cloudflare Email Service."),
    ) -> None:
        result = run_publish_workflow(
            repo_root=repo,
            engine=engine,
            backend=backend,
            tag=tag,
            registry=registry,
            mirror_registry=mirror_registry,
            base_image=base_image,
            soc_version=soc_version,
            push=push,
            confirm_publish=confirm_publish,
            allow_dirty=allow_dirty,
            allow_mutable_base=allow_mutable_base,
            sign_image=sign,
            run_sbom=sbom,
            notify=notify,
        )
        typer.echo(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
        if result.status == "FAILED":
            raise typer.Exit(code=1)

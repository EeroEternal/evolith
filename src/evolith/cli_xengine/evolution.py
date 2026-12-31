"""XEngine CLI commands: evolution."""

from __future__ import annotations

import os
import shlex
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape as markup_escape
from rich.table import Table

from evolith.cli_xengine.common import build_xengine_task, detect_local_upstream_sha
from evolith.models import EvolutionPlane
from evolith.xengine.promotion import accepted_repo
from evolith.xengine.self_host_rollout import HttpCanaryCommandDriver
from evolith.xengine.shadow_calibration import is_external_commercial_api_base
from evolith.xengine.task import XEngineRSITask


def build_self_host_driver_from_cli(
    task: XEngineRSITask,
    *,
    deploy_cmd: str | None,
    switch_cmd: str | None,
    rollback_cmd: str | None,
) -> HttpCanaryCommandDriver | None:
    """Build `HttpCanaryCommandDriver` when `--enable-self-host-rollout` is explicitly authorized.

    Fail-closed: returns `None` when rollout is disabled, and raises `typer.BadParameter`
    when rollout is enabled without all three lifecycle commands or without a non-external
    self-hosted `proposer_api_base`.
    """
    if not task.enable_self_host_rollout:
        return None
    missing = [
        flag
        for flag, val in (
            ("--self-host-deploy-cmd", deploy_cmd),
            ("--self-host-switch-cmd", switch_cmd),
            ("--self-host-rollback-cmd", rollback_cmd),
        )
        if not val or not val.strip()
    ]
    if missing:
        raise typer.BadParameter(
            f"[Evolith-Rollout-CLI-01] `--enable-self-host-rollout` requires driver hooks {missing} "
            "| refusing to authorize rollout without explicit deploy, switch, and rollback commands "
            "| Fix: pass --self-host-deploy-cmd, --self-host-switch-cmd, and --self-host-rollback-cmd."
        )
    api_base = (task.proposer_api_base or "").strip()
    if not api_base or is_external_commercial_api_base(api_base):
        raise typer.BadParameter(
            f"[Evolith-Rollout-CLI-02] `--enable-self-host-rollout` requires a non-external self-hosted "
            f"`--proposer-api-base` (got {api_base!r}) "
            "| cannot manage rollout/rollback against an external commercial API "
            "| Fix: point `--proposer-api-base` at your local XEngine/Nebula `/v1` endpoint."
        )
    assert deploy_cmd is not None and switch_cmd is not None and rollback_cmd is not None
    return HttpCanaryCommandDriver(
        production_api_base=api_base,
        candidate_repo=accepted_repo(task.state_dir),
        model=task.proposer_model,
        deploy_cmd=shlex.split(deploy_cmd),
        switch_cmd=shlex.split(switch_cmd),
        rollback_cmd=shlex.split(rollback_cmd),
        api_key=os.environ.get("EVOLITH_PROPOSER_API_KEY", ""),
        timeout_sec=float(task.local_timeout_sec),
    )


def register_evolution_commands(app: typer.Typer, console: Console) -> None:
    @app.command("xengine-evolve")
    def xengine_evolve_cmd(
        source: str = typer.Option("../XEngine", "--source", envvar="EVOLITH_XENGINE_REPO"),
        host: str | None = typer.Option(None, "--host", envvar="EVOLITH_XENGINE_HOST"),
        user: str | None = typer.Option(None, "--user", envvar="EVOLITH_XENGINE_USER"),
        model_dir: str | None = typer.Option(
            None,
            "--model-dir",
            envvar="EVOLITH_XENGINE_MODEL_DIR",
            help="Remote model weights directory mounted read-only into benchmark containers.",
        ),
        rustup_root: str | None = typer.Option(
            None,
            "--rustup-root",
            envvar="EVOLITH_XENGINE_RUSTUP_ROOT",
            help="Optional remote rustup installation prefix containing cargo/ and rustup/.",
        ),
        baseline_sha: str | None = typer.Option(None, "--baseline-sha"),
        generations: int = typer.Option(1, "--generations", min=1, max=100),
        local_timeout: int | None = typer.Option(None, "--local-timeout", min=1),
        campaign: str = typer.Option(
            "auto",
            "--campaign",
            "-c",
            help="Target campaign ('auto', 'none', 't1-1', 't1-2', 't1-3', 't2-1', 't2-2', 't2-3').",
        ),
        propose_only: bool = typer.Option(
            False,
            "--propose-only",
            help="Run proposer + local/RedTeam/dispatch gates and freeze archives without remote SSH.",
        ),
        proposer: str = typer.Option(
            "kimi",
            "--proposer",
            help="Proposer backend: 'kimi', 'agy' (Antigravity CLI), 'openai', 'xengine', 'nebula', or 'gemini'.",
        ),
        proposer_api_base: str | None = typer.Option(
            None,
            "--proposer-api-base",
            help="OpenAI-compatible `/v1` base URL when `--proposer openai|xengine|nebula` is selected.",
        ),
        proposer_model: str | None = typer.Option(
            None,
            "--proposer-model",
            help="Served model ID for `--proposer openai`.",
        ),
        gpu_smoke: bool = typer.Option(
            False,
            "--gpu-smoke",
            help="Run fast container GPU smoke tests before full 475 GiB benchmark sweeps.",
        ),
        hw_profile: str | None = typer.Option(
            None,
            "--hw-profile",
            envvar="EVOLITH_XENGINE_HW_PROFILE",
            help="Hardware profile ('auto', 'sm120-1x5090-tp1', 'sm120-4x5090-tp4', 'sm120-8x5090-tp8', 'sm120-8x5090-dp2tp4', 'sm120-8x6000d-tp8', 'sm90-8xh100-tp8').",
        ),
        bench_profile: str | None = typer.Option(
            None,
            "--bench-profile",
            envvar="EVOLITH_XENGINE_BENCH_PROFILE",
            help="Benchmark tier profile ('custom', 'short-throughput', 'longctx-agent', 'qwen4-5090-tp1', 'qwen4-5090-multi').",
        ),
        sudo: bool = typer.Option(
            False,
            "--sudo",
            envvar="EVOLITH_XENGINE_SUDO",
            help="Allow remote sudo fallback for Docker when SSH user is not in the docker group.",
        ),
        scout_probe: bool = typer.Option(
            False,
            "--scout-probe",
            help="Enable endogenous Stage-1 Scout GPU microbenchmark probe before final patch synthesis.",
        ),
        gdrive_folder_id: str | None = typer.Option(
            None,
            "--gdrive-folder-id",
            envvar="EVOLITH_GDRIVE_FOLDER_ID",
            help="Optional Google Drive folder ID to automatically archive statistical benchmark artifacts.",
        ),
        screen_repeats: int | None = typer.Option(
            None,
            "--screen-repeats",
            min=1,
            help="Screen-stage benchmark repeats (>=2 required when --screen-cv-threshold is set).",
        ),
        screen_cv_threshold: float | None = typer.Option(
            None,
            "--screen-cv-threshold",
            min=0.0,
            help="Optional P4 screen-stage throughput CV early-stop threshold (e.g. 0.05 for 5%).",
        ),
        divide_and_conquer: bool = typer.Option(
            False,
            "--divide-and-conquer",
            help="Enable Phase-Map divide-and-conquer mode with parallel fresh-context workers and orthogonal composition.",
        ),
        fanout: int | None = typer.Option(
            None,
            "--fanout",
            min=1,
            max=8,
            help="Number of parallel phase workers per generation (defaults to 3 with --divide-and-conquer).",
        ),
        fanout_fix_attempts: int | None = typer.Option(
            None,
            "--fanout-fix-attempts",
            min=0,
            max=2,
            help="Lightweight fresh-context Fixer retries per failing phase worker (default: 1).",
        ),
        no_tree_search: bool = typer.Option(
            False,
            "--no-tree-search",
            help="Disable 3-branch tree search (Auto-Compose + Surgical Repair + Explore) and run linear exploration only.",
        ),
        max_repairs: int | None = typer.Option(
            None,
            "--max-repairs",
            min=0,
            max=3,
            help="Maximum surgical repair child attempts per promising single-boundary failure (default: 1).",
        ),
        hot_reload_admin_url: str | None = typer.Option(
            None,
            "--hot-reload-admin-url",
            envvar="EVOLITH_XENGINE_HOT_RELOAD_ADMIN_URL",
            help="Optional resident `xengine serve --enable-hot-reload` admin URL (e.g. http://127.0.0.1:18592).",
        ),
        hot_reload_public_url: str | None = typer.Option(
            None,
            "--hot-reload-public-url",
            envvar="EVOLITH_XENGINE_HOT_RELOAD_PUBLIC_URL",
            help="Optional resident `xengine serve` public URL paired with --hot-reload-admin-url.",
        ),
        advisor_backend: str | None = typer.Option(
            None,
            "--advisor-backend",
            envvar="EVOLITH_XENGINE_ADVISOR_BACKEND",
            help="Optional heterogeneous advisor proposer backend ('kimi', 'agy', 'openai', 'gemini') invoked by StagnationDoctor.",
        ),
        advisor_model: str | None = typer.Option(
            None,
            "--advisor-model",
            envvar="EVOLITH_XENGINE_ADVISOR_MODEL",
            help="Optional model override for --advisor-backend.",
        ),
        replay_contract: Path | None = typer.Option(None, "--replay-contract", exists=True),
        fa4_execution: Path | None = typer.Option(
            None, "--fa4-execution", exists=True, dir_okay=False,
            help="Require a fresh FA4 GPU challenge using this trusted JSON entrypoint and key count.",
        ),
        enable_self_host_rollout: bool = typer.Option(
            False,
            "--enable-self-host-rollout",
            help="Explicitly authorize canary-gated upgrade & automatic rollback of the Agent-serving XEngine (default: disabled).",
        ),
        self_host_deploy_cmd: str | None = typer.Option(
            None,
            "--self-host-deploy-cmd",
            envvar="EVOLITH_SELF_HOST_DEPLOY_CMD",
            help="Shell command deploying an accepted branch to a staging XEngine endpoint (required with --enable-self-host-rollout).",
        ),
        self_host_switch_cmd: str | None = typer.Option(
            None,
            "--self-host-switch-cmd",
            envvar="EVOLITH_SELF_HOST_SWITCH_CMD",
            help="Shell command switching live Agent traffic to the verified staging XEngine endpoint.",
        ),
        self_host_rollback_cmd: str | None = typer.Option(
            None,
            "--self-host-rollback-cmd",
            envvar="EVOLITH_SELF_HOST_ROLLBACK_CMD",
            help="Shell command rolling back live Agent traffic to the previous verified XEngine commit.",
        ),
        self_host_max_slowdown: float | None = typer.Option(
            None,
            "--self-host-max-slowdown",
            min=0.5,
            max=2.0,
            help="Maximum allowed canary slowdown ratio during self-host rollout (default: 1.05).",
        ),
    ) -> None:
        """Evaluate XEngine patches and create isolated local branches without default deployment (opt-in self-host rollout)."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.loop import XEngineRSILoop
        from evolith.xengine.proposer import build_proposer

        task = build_xengine_task(
            source=source,
            host=host,
            user=user,
            model_dir=model_dir,
            rustup_root=rustup_root,
            baseline_sha=baseline_sha,
            propose_only=propose_only,
            extra_fields={
                "agent_replay_contract": replay_contract,
                "fa4_execution": fa4_execution,
                "max_generations": generations,
                "local_timeout_sec": local_timeout,
                "campaign": campaign,
                "proposer_backend": proposer,
                "proposer_api_base": proposer_api_base,
                "proposer_model": proposer_model,
                "enable_gpu_smoke": gpu_smoke,
                "hardware_profile": hw_profile,
                "benchmark_profile": bench_profile,
                "remote_sudo": sudo,
                "enable_scout_probe": scout_probe,
                "gdrive_folder_id": gdrive_folder_id,
                "screen_repeats": screen_repeats,
                "screen_cv_threshold": screen_cv_threshold,
                "divide_and_conquer": divide_and_conquer,
                "fanout": fanout,
                "fanout_max_fix_attempts": fanout_fix_attempts,
                "enable_tree_search": not no_tree_search,
                "max_repairs_per_candidate": max_repairs,
                "xengine_hot_reload_admin_url": hot_reload_admin_url,
                "xengine_hot_reload_public_url": hot_reload_public_url,
                "enable_self_host_rollout": enable_self_host_rollout,
                "self_host_rollout_max_latency_regression": self_host_max_slowdown,
            },
        )
        self_host_driver = build_self_host_driver_from_cli(
            task,
            deploy_cmd=self_host_deploy_cmd,
            switch_cmd=self_host_switch_cmd,
            rollback_cmd=self_host_rollback_cmd,
        )
        advisor_proposer = None
        if advisor_backend and advisor_backend.strip():
            advisor_task = task.model_copy(
                update={
                    "proposer_backend": advisor_backend.strip(),
                    "proposer_model": (
                        advisor_model.strip()
                        if advisor_model and advisor_model.strip()
                        else task.proposer_model
                    ),
                }
            )
            advisor_proposer = build_proposer(advisor_task)
        with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
            if advisor_proposer is not None and self_host_driver is not None:
                statuses = XEngineRSILoop(
                    task,
                    archive=archive,
                    advisor_proposer=advisor_proposer,
                    self_host_driver=self_host_driver,
                ).run()
            elif advisor_proposer is not None:
                statuses = XEngineRSILoop(
                    task, archive=archive, advisor_proposer=advisor_proposer
                ).run()
            elif self_host_driver is not None:
                statuses = XEngineRSILoop(
                    task, archive=archive, self_host_driver=self_host_driver
                ).run()
            else:
                statuses = XEngineRSILoop(task, archive=archive).run()
        for status in statuses:
            console.print(f"xengine candidate: {status.value}")

    @app.command("xengine-submit")
    def xengine_submit_cmd(
        patch: str = typer.Option(..., "--patch", "-p", help="xengine git diff or EvoKernels git diff --full-index."),
        hypothesis: str = typer.Option(
            ...,
            "--hypothesis",
            help="Mechanistic bottleneck & speedup hypothesis for lineage memory.",
        ),
        niche_key: str = typer.Option(
            "(plane=auto,target=deepseek_v41)",
            "--niche-key",
            help="MAP-Elites / 2-Strike circuit breaker niche key.",
        ),
        summary: str = typer.Option(
            "",
            "--summary",
            help="Concise summary of the code mutation.",
        ),
        source: str = typer.Option("../XEngine", "--source", envvar="EVOLITH_XENGINE_REPO"),
        host: str | None = typer.Option(None, "--host", envvar="EVOLITH_XENGINE_HOST"),
        user: str | None = typer.Option(None, "--user", envvar="EVOLITH_XENGINE_USER"),
        model_dir: str | None = typer.Option(
            None,
            "--model-dir",
            envvar="EVOLITH_XENGINE_MODEL_DIR",
            help="Remote model weights directory mounted read-only into benchmark containers.",
        ),
        rustup_root: str | None = typer.Option(
            None,
            "--rustup-root",
            envvar="EVOLITH_XENGINE_RUSTUP_ROOT",
            help="Optional remote rustup installation prefix containing cargo/ and rustup/.",
        ),
        baseline_sha: str | None = typer.Option(None, "--baseline-sha"),
        local_timeout: int | None = typer.Option(None, "--local-timeout", min=1),
        campaign: str = typer.Option(
            "none",
            "--campaign",
            "-c",
            help="Target campaign ('none', 'auto', 't1-1', 't1-2', 't1-3', 't2-1', 't2-2', 't2-3').",
        ),
        propose_only: bool = typer.Option(
            False,
            "--propose-only",
            help="Run Coordinator local/RedTeam/dispatch gates and freeze archives without remote SSH.",
        ),
        gpu_smoke: bool = typer.Option(
            False,
            "--gpu-smoke",
            help="Run fast container GPU smoke tests before full 475 GiB benchmark sweeps.",
        ),
        hw_profile: str | None = typer.Option(
            None,
            "--hw-profile",
            envvar="EVOLITH_XENGINE_HW_PROFILE",
            help="Hardware profile ('auto', 'sm120-1x5090-tp1', 'sm120-4x5090-tp4', 'sm120-8x5090-tp8', 'sm120-8x5090-dp2tp4', 'sm120-8x6000d-tp8', 'sm90-8xh100-tp8').",
        ),
        bench_profile: str | None = typer.Option(
            None,
            "--bench-profile",
            envvar="EVOLITH_XENGINE_BENCH_PROFILE",
            help="Benchmark tier profile ('custom', 'short-throughput', 'longctx-agent', 'qwen4-5090-tp1', 'qwen4-5090-multi').",
        ),
        sudo: bool = typer.Option(
            False,
            "--sudo",
            envvar="EVOLITH_XENGINE_SUDO",
            help="Allow remote sudo fallback for Docker when SSH user is not in the docker group.",
        ),
        gdrive_folder_id: str | None = typer.Option(
            None,
            "--gdrive-folder-id",
            envvar="EVOLITH_GDRIVE_FOLDER_ID",
            help="Optional Google Drive folder ID to automatically archive statistical benchmark artifacts.",
        ),
        replay_contract: Path | None = typer.Option(None, "--replay-contract", exists=True),
        fa4_execution: Path | None = typer.Option(
            None, "--fa4-execution", exists=True, dir_okay=False,
            help="Require a fresh FA4 GPU challenge using this trusted JSON entrypoint and key count.",
        ),
    ) -> None:
        """Submit a unified diff directly through Evolith's full Coordinator gates, screen, and 3-round verify."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.loop import XEngineRSILoop
        from evolith.xengine.proposer import PatchProposer

        task = build_xengine_task(
            source=source,
            host=host,
            user=user,
            model_dir=model_dir,
            rustup_root=rustup_root,
            baseline_sha=baseline_sha,
            propose_only=propose_only,
            extra_fields={
                "agent_replay_contract": replay_contract,
                "fa4_execution": fa4_execution,
                "max_generations": 1,
                "local_timeout_sec": local_timeout,
                "campaign": campaign,
                "enable_gpu_smoke": gpu_smoke,
                "hardware_profile": hw_profile,
                "benchmark_profile": bench_profile,
                "remote_sudo": sudo,
                "gdrive_folder_id": gdrive_folder_id,
            },
        )
        proposer = PatchProposer(
            Path(patch),
            hypothesis=hypothesis,
            niche_key=niche_key,
            patch_summary=summary,
        )
        with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
            statuses = XEngineRSILoop(task, archive=archive, proposer=proposer).run()
        for status in statuses:
            console.print(f"xengine candidate: {status.value}")

    @app.command("xengine-sync-gdrive")
    def xengine_sync_gdrive_cmd(
        folder_id: str = typer.Option(
            ...,
            "--folder-id",
            envvar="EVOLITH_GDRIVE_FOLDER_ID",
            help="Destination Google Drive folder ID for statistical benchmark archiving.",
        ),
        state_dir: str = typer.Option(
            ".evolith/xengine-rsi",
            "--state-dir",
            help="Local Evolith RSI state directory containing archive.sqlite3 and evidence/.",
        ),
        benchmark_dir: list[str] = typer.Option(
            [],
            "--benchmark-dir",
            "-b",
            help="Additional benchmark artifact directory (e.g., docs/benchmarks/...) to sync.",
        ),
        campaign_folder: str = typer.Option(
            "evolith_rsi_runs",
            "--campaign-folder",
            help="Subfolder name under the Google Drive root folder for state_dir artifacts.",
        ),
    ) -> None:
        """Sync local Evolith statistical benchmark telemetry, lineage CSV, and reports to Google Drive."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.gdrive_sync import GDriveBenchmarkSync

        resolved_state = Path(state_dir).expanduser().resolve()
        rows = None
        db_file = resolved_state / "archive.sqlite3"
        if db_file.is_file():
            with XEngineArchive(db_file) as archive:
                rows = archive.list_candidates()
        syncer = GDriveBenchmarkSync(folder_id)
        report = syncer.sync_state_and_benchmarks(
            resolved_state,
            archive_rows=rows,
            benchmark_dirs=tuple(Path(p).expanduser().resolve() for p in benchmark_dir),
            campaign_folder_name=campaign_folder,
        )
        console.print(
            f"Synced to {report.folder_url}: "
            f"{len(report.uploaded_files)} uploaded, {len(report.updated_files)} updated"
        )
        if report.errors:
            for err in report.errors:
                console.print(f"[yellow]warn:[/yellow] {markup_escape(err)}")

    @app.command("xengine-campaigns")
    def xengine_campaigns_cmd() -> None:
        """List ROI-ranked xengine optimization campaigns and their 2-Strike circuit breaker status."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.campaigns import list_campaigns, resolve_campaign

        db_path = Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3"
        upstream_sha = detect_local_upstream_sha()
        blocked: dict[str, list[str]] = {}
        parent: str | None = None
        if db_path.is_file():
            with XEngineArchive(db_path) as archive:
                parent = archive.current_parent(upstream_sha=upstream_sha)
                blocked = archive.blocked_niches(strike_limit=2, parent_id=parent)

        parent_label = parent or (f"frozen@{upstream_sha}" if upstream_sha else "frozen-xengine-baseline")
        next_auto = resolve_campaign("auto", blocked)
        table = Table(
            title=(
                f"xengine ROI-Ranked Optimization Campaigns "
                f"(parent: {markup_escape(str(parent_label))}, "
                f"auto -> {next_auto.priority_rank if next_auto else 'exhausted'})"
            ),
            show_lines=True,
        )
        table.add_column("Rank", style="cyan", no_wrap=True)
        table.add_column("Campaign ID", no_wrap=True)
        table.add_column("Plane", no_wrap=True)
        table.add_column("Expected Gain")
        table.add_column("Status", justify="center", no_wrap=True)
        table.add_column("Scoped Allowed Roots")

        for spec in list_campaigns():
            is_frozen = spec.primary_niche_key in blocked
            if is_frozen:
                status_cell = "[bold red]FROZEN (2-Strike)[/bold red]"
            elif next_auto and spec.campaign_id == next_auto.campaign_id:
                status_cell = "[bold green]NEXT (auto)[/bold green]"
            else:
                status_cell = "[green]READY[/green]"
            plane_label = "L1 Kernel" if spec.plane == EvolutionPlane.L1_KERNEL else "L2 Scheduler"
            table.add_row(
                spec.priority_rank,
                spec.campaign_id,
                plane_label,
                spec.expected_gain,
                status_cell,
                "\n".join(spec.allowed_roots),
            )
        console.print(table)

    @app.command("xengine-resume")
    def xengine_resume_cmd(
        candidate_id: str,
        source: str = typer.Option("../XEngine", "--source", envvar="EVOLITH_XENGINE_REPO"),
        host: str | None = typer.Option(None, "--host", envvar="EVOLITH_XENGINE_HOST"),
        user: str | None = typer.Option(None, "--user", envvar="EVOLITH_XENGINE_USER"),
        model_dir: str | None = typer.Option(
            None,
            "--model-dir",
            envvar="EVOLITH_XENGINE_MODEL_DIR",
            help="Remote model weights directory mounted read-only into benchmark containers.",
        ),
        rustup_root: str | None = typer.Option(
            None,
            "--rustup-root",
            envvar="EVOLITH_XENGINE_RUSTUP_ROOT",
            help="Optional remote rustup installation prefix containing cargo/ and rustup/.",
        ),
        baseline_sha: str | None = typer.Option(None, "--baseline-sha"),
        gpu_smoke: bool = typer.Option(
            False,
            "--gpu-smoke",
            help="Run fast container GPU smoke tests when resuming pre-screen candidates.",
        ),
        replay_contract: Path | None = typer.Option(None, "--replay-contract", exists=True),
        fa4_execution: Path | None = typer.Option(
            None, "--fa4-execution", exists=True, dir_okay=False,
            help="Require a fresh FA4 GPU challenge using this trusted JSON entrypoint and key count.",
        ),
    ) -> None:
        """Resume an interrupted xengine candidate from frozen source archives and round checkpoints."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.loop import XEngineRSILoop

        task = build_xengine_task(
            source=source,
            host=host,
            user=user,
            model_dir=model_dir,
            rustup_root=rustup_root,
            baseline_sha=baseline_sha,
            propose_only=False,
            extra_fields={
                "agent_replay_contract": replay_contract,
                "fa4_execution": fa4_execution,
                "enable_gpu_smoke": gpu_smoke,
            },
        )
        with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
            try:
                status = XEngineRSILoop(task, archive=archive).resume(candidate_id)
            except KeyError:
                console.print(f"Unknown xengine candidate: {markup_escape(candidate_id)}")
                raise typer.Exit(code=1) from None
        console.print(f"xengine candidate {markup_escape(candidate_id)}: {status.value}")

    @app.command("xengine-status")
    def xengine_status_cmd() -> None:
        """Show isolated xengine candidate lineage and the best verified baseline."""
        from evolith.xengine.archive import XEngineArchive

        upstream_sha = detect_local_upstream_sha()
        with XEngineArchive(Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3") as archive:
            entries = archive.list_candidates()
            parent = archive.current_parent(upstream_sha=upstream_sha)
            stats = archive.origin_stats()
            incumbent = archive.current_incumbent()
            cal = archive.screening_calibration_stats()
        if not entries:
            console.print("No xengine candidates recorded.")
            return
        parent_label = parent or (f"frozen baseline ({upstream_sha})" if upstream_sha else "frozen baseline")
        table = Table(
            title=f"xengine RSI (best verified parent: {markup_escape(str(parent_label))})"
        )
        table.add_column("Candidate", no_wrap=True)
        table.add_column("Parent", no_wrap=True)
        table.add_column("Origin", no_wrap=True)
        table.add_column("LOC", justify="right", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Gain", justify="right", no_wrap=True)
        table.add_column("Summary")
        for entry in entries:
            hyp = str(entry.get("hypothesis") or entry.get("patch_summary") or "")
            detail = str(entry.get("failure_reason") or entry.get("metric_delta") or "")
            plane_short = (
                str(entry.get("plane") or "")
                .replace("l1_kernel", "L1")
                .replace("l2_scheduler", "L2")
            )
            prefix = f"[{plane_short}] " if plane_short else ""
            summary = prefix + (f"{hyp} | {detail}".strip(" |") or "-")
            table.add_row(
                markup_escape(str(entry["candidate_id"])),
                markup_escape(str(entry["parent_id"] or "-")),
                markup_escape(str(entry.get("origin") or "proposer")),
                str(entry.get("changed_lines") or 0),
                markup_escape(str(entry["status"])),
                f"{float(entry['geomean_gain']):.2%}",
                markup_escape(summary[:120]),
            )
        console.print(table)
        console.print(
            f"Autonomous accepted: {stats['autonomous_accepted']}/{stats['total_accepted']} "
            f"({float(stats['autonomous_accepted_ratio']):.1%}) | "
            f"Manual baseline overrides: {stats['manual_overrides']}"
        )
        if incumbent is not None:
            console.print(
                f"Incumbent #{incumbent['incumbent_id']} ({incumbent['event_kind']}): "
                f"sha={incumbent['upstream_sha'] or '-'} "
                f"stack={str(incumbent['patch_stack_hash'])[:12]} "
                f"gate={str(incumbent['gate_contract_sha256'])[:12] or '-'}"
            )
        if int(cal["screen_evaluated"]) > 0:
            console.print(
                f"Screen->Verify calibration: pass_rate={float(cal['screen_pass_rate']):.1%}, "
                f"false_positive_rate={float(cal['screen_false_positive_rate']):.1%}, "
                f"mean_decay={float(cal['mean_screen_to_verify_decay']):+.2%}"
            )

    @app.command("xengine-evidence")
    def xengine_evidence_cmd(
        candidate_id: str,
        events: bool = typer.Option(
            False, "--events", help="Also print recorded lifecycle events for this candidate."
        ),
    ) -> None:
        """Print the evidence directory (and optional event trail) for a xengine candidate."""
        from evolith.xengine.archive import XEngineArchive

        with XEngineArchive(Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3") as archive:
            try:
                evidence = archive.evidence_dir(candidate_id)
            except KeyError:
                console.print(f"Unknown xengine candidate: {markup_escape(candidate_id)}")
                raise typer.Exit(code=1) from None
            event_rows = archive.list_events(candidate_id) if events else []
        console.print(markup_escape(str(evidence)))
        for ev in event_rows:
            line = f"[{ev['event_type']}] stage={ev['stage']} status={ev['status']} {ev['detail']}".rstrip()
            console.print(markup_escape(line))

    @app.command("xengine-probe")
    def xengine_probe_cmd(
        script: str = typer.Option(..., "--script", "-s", help="Python operator/collective probe script."),
        patch: str | None = typer.Option(None, "--patch", "-p", help="Optional unified git diff to apply before probing."),
        output: str = typer.Option(
            ".evolith/xengine-rsi/probes/latest-probe.json",
            "--output",
            "-o",
            help="Local path to save downloaded JSON probe telemetry.",
        ),
        source: str = typer.Option("../XEngine", "--source", envvar="EVOLITH_XENGINE_REPO"),
        host: str | None = typer.Option(None, "--host", envvar="EVOLITH_XENGINE_HOST"),
        user: str | None = typer.Option(None, "--user", envvar="EVOLITH_XENGINE_USER"),
        baseline_sha: str | None = typer.Option(None, "--baseline-sha"),
    ) -> None:
        """Run a fast isolated 8-GPU microbenchmark probe without loading full 475 GiB model weights."""
        import shutil
        import subprocess
        import tempfile
        import uuid

        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.remote import XEngineRemoteRunner
        from evolith.xengine.workspace import XEngineWorkspace

        script_path = Path(script).expanduser().resolve()
        if not script_path.is_file():
            raise typer.BadParameter(f"Probe script not found: {script_path}")

        task = build_xengine_task(
            source=source,
            host=host,
            user=user,
            model_dir=None,
            rustup_root=None,
            baseline_sha=baseline_sha,
            propose_only=False,
            extra_fields={},
        )
        ws = XEngineWorkspace(task)
        upstream_sha = ws.upstream_head_sha()
        accepted_patches: list[bytes] = []
        db_file = task.state_dir / "archive.sqlite3"
        if db_file.is_file():
            with XEngineArchive(db_file) as archive:
                accepted_patches = archive.accepted_patches(upstream_sha=upstream_sha)
        probe_id = f"probe-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory() as td:
            tmp_dir = Path(td)
            cand_dir = ws.create_candidate(probe_id, accepted_patches)
            try:
                if patch:
                    patch_bytes = Path(patch).expanduser().resolve().read_bytes()
                    subprocess.run(["git", "apply", "-"], input=patch_bytes, cwd=cand_dir, check=True)
                tar_path = ws.freeze_source(cand_dir, tmp_dir / "probe-src.tar.gz")
            finally:
                shutil.rmtree(cand_dir, ignore_errors=True)
            out_path = XEngineRemoteRunner(task).run_probe(
                probe_id, tar_path, script_path, Path(output).expanduser().resolve()
            )
        console.print(markup_escape(str(out_path)))

    @app.command("xengine-compose")
    def xengine_compose_cmd(
        min_gain: float = typer.Option(0.015, "--min-gain", help="Minimum near-miss Verify geomean gain."),
        max_gain: float = typer.Option(0.0299, "--max-gain", help="Maximum near-miss Verify geomean gain."),
        output_patch: str | None = typer.Option(
            None, "--output-patch", "-o", help="Optional output path to write the top composed diff."
        ),
        ablation_dir: str | None = typer.Option(
            None,
            "--ablation-dir",
            help="Optional directory to emit a Baseline / A / B / A+B four-arm ablation bundle for the top orthogonal pair.",
        ),
    ) -> None:
        """Discover orthogonal near-miss stepping-stone pairs & failure clusters in archive.sqlite3."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.composer import (
            build_four_arm_ablation_plan,
            cluster_remote_failures,
            compose_patch_pair,
            find_orthogonal_stepping_stone_pairs,
        )

        db_path = Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3"
        if not db_path.is_file():
            console.print("No archive.sqlite3 found.")
            return

        upstream_sha = detect_local_upstream_sha()
        with XEngineArchive(db_path) as archive:
            parent = archive.current_parent(upstream_sha=upstream_sha)
            pairs = find_orthogonal_stepping_stone_pairs(
                archive,
                upstream_sha=upstream_sha,
                parent_id=parent,
                min_gain=min_gain,
                max_gain=max_gain,
            )
            clusters = cluster_remote_failures(archive)
            if (output_patch or ablation_dir) and pairs:
                top = pairs[0]
                left_p = bytes(archive.get_candidate(top.left_id)["patch"] or b"")
                right_p = bytes(archive.get_candidate(top.right_id)["patch"] or b"")
                base_tree = Path.cwd() / "targets/xengine/upstream"
                if output_patch:
                    combined = compose_patch_pair(base_tree, left_p, right_p)
                    out_file = Path(output_patch).expanduser().resolve()
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(combined)
                    console.print(
                        f"[green]Wrote composed patch ({len(combined)} bytes): {markup_escape(str(out_file))}[/green]"
                    )
                if ablation_dir:
                    ab_out = Path(ablation_dir).expanduser().resolve()
                    ab_plan = build_four_arm_ablation_plan(
                        base_tree,
                        left_id=top.left_id,
                        left_patch=left_p,
                        left_files=top.left_files,
                        right_id=top.right_id,
                        right_patch=right_p,
                        right_files=top.right_files,
                        output_dir=ab_out,
                        upstream_sha=upstream_sha,
                        parent_id=parent,
                    )
                    console.print(
                        f"[green]Wrote 4-arm ablation bundle ({len(ab_plan.arms)} arms): "
                        f"{markup_escape(str(ab_out / 'four-arm-ablation-plan.json'))}[/green]"
                    )

        table = Table(title="Orthogonal Stepping-Stone Composition Queue", show_lines=True)
        table.add_column("Left Candidate", style="cyan", no_wrap=True)
        table.add_column("Right Candidate", style="cyan", no_wrap=True)
        table.add_column("Est. Combined Gain", justify="right", style="green")
        table.add_column("LOC", justify="right")
        table.add_column("Disjoint Files")
        for p in pairs:
            table.add_row(
                f"{p.left_id} ({p.left_gain:+.2%})",
                f"{p.right_id} ({p.right_gain:+.2%})",
                f"{p.additive_gain_estimate:+.2%}",
                str(p.combined_loc),
                markup_escape(", ".join((*p.left_files, *p.right_files))),
            )
        console.print(table)

        if clusters:
            ctable = Table(title="Evening Gate Failure Clusters", show_lines=True)
            ctable.add_column("Category", style="yellow")
            ctable.add_column("Count", justify="right")
            ctable.add_column("Sample Root Cause")
            for c in clusters:
                ctable.add_row(c.category, str(c.count), markup_escape(c.sample_reason[:110]))
            console.print(ctable)

    @app.command("xengine-override")
    def xengine_override_cmd(
        new_sha: str = typer.Option(..., "--new-sha", help="New upstream SHA being promoted manually."),
        reason: str = typer.Option(..., "--reason", help="Explicit audit rationale for this manual baseline override."),
        previous_sha: str = typer.Option("", "--previous-sha", help="Previous upstream SHA (auto-detected if omitted)."),
        candidate_id: str = typer.Option("", "--candidate-id", help="Optional associated candidate ID."),
        min_geomean_gain: float = typer.Option(0.03, "--min-geomean-gain", help="Active gate min_geomean_gain at override time."),
        repeats: int = typer.Option(4, "--repeats", help="Active gate repeats at override time."),
        min_paired_se_z: float = typer.Option(2.0, "--min-paired-se-z", help="Active gate min_paired_se_z at override time."),
    ) -> None:
        """Record an explicit, auditable manual baseline override in the append-only archive lineage."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.gates import build_gate_contract
        from evolith.xengine.task import XEngineRSITask

        prev = previous_sha.strip() or (detect_local_upstream_sha() or "")
        task = XEngineRSITask(
            project_root=Path.cwd(),
            source_repo=Path.cwd() / "targets/xengine/upstream",
            min_geomean_gain=min_geomean_gain,
            repeats=repeats,
            min_paired_se_z=min_paired_se_z,
        )
        gate_contract, _ = build_gate_contract(task)
        db_path = Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3"
        with XEngineArchive(db_path) as archive:
            rec = archive.record_manual_override(
                previous_sha=prev,
                new_sha=new_sha,
                reason=reason,
                active_gate_config=gate_contract,
                candidate_id=candidate_id,
            )
        console.print(
            f"[yellow]Recorded manual baseline override #{rec['override_id']}:[/yellow] "
            f"{markup_escape(str(rec['previous_sha'] or '<none>'))} -> "
            f"{markup_escape(str(rec['new_sha']))} "
            f"(gate_sha={str(rec['gate_contract_sha256'])[:12]})"
        )

    @app.command("xengine-anchor-check")
    def xengine_anchor_check_cmd(
        measured_gain: float = typer.Option(..., "--gain", help="Measured geomean gain of current incumbent vs initial frozen anchor (e.g. 0.049 for +4.9%)."),
        passed: bool = typer.Option(True, "--passed/--failed", help="Whether the cumulative gain vs initial anchor passed."),
        detail: str = typer.Option("", "--detail", help="Optional verification notes or evidence path."),
    ) -> None:
        """Record a direct comparison between the current incumbent and the initial frozen anchor."""
        from evolith.xengine.archive import XEngineArchive

        db_path = Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3"
        with XEngineArchive(db_path) as archive:
            inc = archive.current_incumbent()
            if inc is None:
                console.print("[red]No current incumbent recorded in archive.[/red]")
                raise typer.Exit(code=1)
            rec = archive.record_anchor_check(
                incumbent_id=int(inc["incumbent_id"]),
                measured_gain_vs_anchor=measured_gain,
                passed=passed,
                detail=detail,
            )
        console.print(
            f"Recorded anchor check #{rec['check_id']} for incumbent #{rec['incumbent_id']} "
            f"vs anchor #{rec['anchor_incumbent_id']}: {float(rec['measured_gain_vs_anchor']):+.2%} "
            f"({'PASSED' if rec['passed'] else 'FAILED'})"
        )

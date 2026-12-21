from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape as markup_escape
from rich.panel import Panel
from rich.table import Table

from evolith.models import EvolutionPlane


def register_xengine(app: typer.Typer, console: Console) -> None:
    def _build_xengine_task(
        *,
        source: str,
        host: str | None,
        user: str | None,
        model_dir: str | None,
        rustup_root: str | None,
        baseline_sha: str | None,
        propose_only: bool,
        extra_fields: dict[str, object],
    ):
        from evolith.xengine.task import XEngineRSITask

        values: dict[str, object] = {
            "project_root": Path.cwd(),
            "source_repo": Path(source).expanduser().resolve(),
            "propose_only": propose_only,
        }
        if host is not None:
            values["remote_host"] = host
        if user is not None:
            values["remote_user"] = user
        if model_dir is not None:
            values["model_dir"] = model_dir
        if rustup_root is not None:
            values["remote_rustup_root"] = rustup_root
        if baseline_sha is not None:
            values["baseline_sha"] = baseline_sha
        for key, val in extra_fields.items():
            if val is not None:
                values[key] = val
        if values.get("agent_replay_contract") is not None:
            from evolith.xengine.replay_contract import ReplayContract

            path = Path(str(values["agent_replay_contract"]))
            values["agent_replay_contract"] = ReplayContract.model_validate_json(path.read_bytes())
        if values.get("fa4_execution") is not None:
            from evolith.xengine.task import Fa4ExecutionSpec

            try:
                values["fa4_execution"] = Fa4ExecutionSpec.model_validate_json(
                    Path(str(values["fa4_execution"])).read_bytes()
                )
            except (OSError, ValueError) as exc:
                raise typer.BadParameter(str(exc), param_hint="--fa4-execution") from exc
        task = XEngineRSITask.model_validate(values)
        if not propose_only and not task.remote_host.strip():
            raise typer.BadParameter(
                "Remote GPU host is required unless --propose-only is set; "
                "pass --host or set EVOLITH_XENGINE_HOST."
            )
        return task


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
            help="Proposer backend: 'kimi', 'agy' (Antigravity CLI), 'openai', or 'gemini'.",
        ),
        proposer_api_base: str | None = typer.Option(
            None,
            "--proposer-api-base",
            help="OpenAI-compatible `/v1` base URL when `--proposer openai` is selected.",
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
    ) -> None:
        """Evaluate XEngine patches and create isolated local branches without deployment."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.loop import XEngineRSILoop
        from evolith.xengine.proposer import build_proposer

        task = _build_xengine_task(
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
            },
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
            if advisor_proposer is not None:
                statuses = XEngineRSILoop(
                    task, archive=archive, advisor_proposer=advisor_proposer
                ).run()
            else:
                statuses = XEngineRSILoop(task, archive=archive).run()
        for status in statuses:
            console.print(f"xengine candidate: {status.value}")


    @app.command("evokernels-check")
    def evokernels_check(
        repo: Path = typer.Argument(..., exists=True, file_okay=False),
        engine: Path = typer.Argument(..., exists=True, file_okay=False),
    ) -> None:
        """Verify SM120 source parity and print per-file SHA-256 digests."""
        from evolith.xengine.evokernels import check_sources

        try:
            console.print_json(data=check_sources(repo, engine))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

    @app.command("xengine-submit")
    def xengine_submit_cmd(
        patch: str = typer.Option(..., "--patch", "-p", help="xengine git diff or EvoKernels SM120 git diff --full-index."),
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

        task = _build_xengine_task(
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


    def _detect_local_upstream_sha() -> str:
        import subprocess

        upstream_dir = Path.cwd() / "targets/xengine/upstream"
        if not (upstream_dir / ".git").exists():
            return ""
        res = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=upstream_dir,
            text=True,
            capture_output=True,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else ""


    @app.command("xengine-campaigns")
    def xengine_campaigns_cmd() -> None:
        """List ROI-ranked xengine optimization campaigns and their 2-Strike circuit breaker status."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.campaigns import list_campaigns, resolve_campaign

        db_path = Path.cwd() / ".evolith/xengine-rsi/archive.sqlite3"
        upstream_sha = _detect_local_upstream_sha()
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

        task = _build_xengine_task(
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

        upstream_sha = _detect_local_upstream_sha()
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

        task = _build_xengine_task(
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


    @app.command("xengine-debug-parity")
    def xengine_debug_parity_cmd(
        parity_json: str = typer.Argument(
            ...,
            help="Path to a xengine parity JSON report to diagnose (INF-2).",
        ),
        max_logit_drift: float = typer.Option(
            8.0,
            "--max-logit-drift",
            help="Maximum allowed cross-mode / mixed-batch top1 logit drift.",
        ),
        require_mixed_canary: bool = typer.Option(
            False,
            "--require-mixed-canary",
            help="Fail if `heterogeneous_mixed_batch` canary section is missing.",
        ),
        allowed_output_param: list[str] | None = typer.Option(
            None,
            "--allowed-output-param",
            help="Trusted writable `.param` name(s) for PTX write-set confinement (`[Evolith-PTX-13]`).",
        ),
        fa4_inputs_sha256: str | None = typer.Option(
            None, "--fa4-inputs-sha256", help="Require the trusted FA4 sample input digest."
        ),
        max_reduction_depth: int = typer.Option(
            8192,
            "--max-reduction-depth",
            min=1,
            max=65536,
            help="Trusted upper bound on reduction depth for Higham error envelopes.",
        ),
        as_json: bool = typer.Option(
            False,
            "--json",
            help="Emit machine-readable JSON diagnostics.",
        ),
    ) -> None:
        """Diagnose parity drift, Triton recompilations, and heterogeneous mixed-batch invariance (INF-2)."""
        import json

        from evolith.xengine.gates import diagnose_parity_report

        report = diagnose_parity_report(
            Path(parity_json).expanduser().resolve(),
            max_cross_mode_logit_drift=max_logit_drift,
            require_mixed_canary=require_mixed_canary,
            allowed_output_params=allowed_output_param,
            fa4_inputs_sha256=fa4_inputs_sha256,
            max_reduction_depth=max_reduction_depth,
        )
        if as_json:
            typer.echo(json.dumps(report, indent=2, sort_keys=True))
        else:
            status = "PASS" if report["passed"] else "FAIL"
            console.print(markup_escape(f"[{status}] parity diagnostics: {report['parity_path']}"))
            mixed = report.get("heterogeneous_mixed_batch")
            if isinstance(mixed, dict) and mixed.get("present"):
                console.print(
                    markup_escape(
                        "  mixed-batch canary: "
                        f"apc_tokens={mixed['apc_chunked_tokens']}, "
                        f"decode_reqs={mixed['decode_requests']}, "
                        f"spec_verify_tokens={mixed['spec_verify_tokens']}, "
                        f"exact_match={mixed['exact_token_match_rate']}, "
                        f"max_drift={mixed['max_logit_drift']}"
                    )
                )
            for reason in report.get("reasons", []):
                console.print(markup_escape(f"  - {reason}"))
        if not report["passed"]:
            raise typer.Exit(code=1)


    @app.command("xengine-memory")
    def xengine_memory_cmd(
        campaign: str = typer.Option(
            "none",
            "--campaign",
            "-c",
            help="Optional campaign ID/alias (e.g. 't1-2', 't1-3', 't2-4') to preview scoped fact filtering.",
        ),
        arch: str | None = typer.Option(
            None,
            "--arch",
            help="Optional accelerator architecture filter (e.g. 'sm120', 'sail_ppu').",
        ),
        markdown: bool = typer.Option(
            False,
            "--markdown",
            help="Render structured `knowledge_packs/` capsules as standalone Markdown.",
        ),
    ) -> None:
        """Preview the local Memory Ring (capsules, stepping stones, directives) injected into xengine prompts."""
        from evolith.core.knowledge_packs import render_knowledge_packs_markdown
        from evolith.xengine.campaigns import resolve_campaign
        from evolith.xengine.memory_ring import load_memory_ring

        spec = resolve_campaign(campaign)
        roots = spec.allowed_roots if spec is not None else ()
        if markdown:
            typer.echo(
                render_knowledge_packs_markdown(
                    Path.cwd(), allowed_roots=roots, hardware_arch=arch
                ),
                nl=False,
            )
            return
        rendered = load_memory_ring(Path.cwd(), allowed_roots=roots, hardware_arch=arch)
        if not rendered:
            console.print("No local memory/ entries found.")
            return
        title_scope = spec.campaign_id if spec is not None else "all allowed_roots"
        console.print(
            Panel(
                markup_escape(rendered),
                title=f"Evolith Local Memory Ring (scope: {markup_escape(title_scope)})",
                border_style="cyan",
            )
        )


    @app.command("xengine-formal-verify")
    def xengine_formal_verify_cmd(
        target: str = typer.Option(
            "targets/xengine/upstream",
            "--target",
            "-t",
            help="Path to xengine source directory to formally verify.",
        ),
        calibrate: bool = typer.Option(
            False,
            "--calibrate",
            help="Run real source-file mutation & historical candidate calibration (requires Z3).",
        ),
        allow_missing_z3: bool = typer.Option(
            False,
            "--allow-missing-z3",
            help="Allow running AST-only checks when Z3 is not installed (default: fail-stop).",
        ),
    ) -> None:
        """Run fail-stop AST + 3-way Z3 SMT verification (and source/historical calibration) on xengine."""
        from evolith.xengine.formal_verifier import (
            FormalVerificationError,
            calibrate_formal_mutations,
            run_formal_verification,
        )

        target_dir = Path(target).expanduser().resolve()
        if not target_dir.is_dir():
            console.print(f"[red]Target directory not found: {markup_escape(str(target_dir))}[/red]")
            raise typer.Exit(code=1)

        try:
            report = run_formal_verification(
                target_dir,
                require_z3=not allow_missing_z3,
                expect_shm_allreduce=True,
            )
        except FormalVerificationError as exc:
            console.print(f"[bold red]FORMAL VERIFICATION FAILED[/bold red]: {markup_escape(str(exc))}")
            raise typer.Exit(code=1) from None

        table = Table(
            title=(
                f"veriserve/vstack Formal Gate [{report.gate_verdict}] "
                f"| z3={'ON' if report.z3_available else 'OFF'} "
                f"| target={markup_escape(target_dir.name)}"
            ),
            show_lines=True,
        )
        table.add_column("Clause ID", style="cyan", no_wrap=True)
        table.add_column("Pillar", style="magenta", no_wrap=True)
        table.add_column("Method", no_wrap=True)
        table.add_column("Scope", justify="right", no_wrap=True)
        table.add_column("Verdict", justify="center", no_wrap=True)
        table.add_column("Anchored Sites / Notes")

        verdict_styles = {
            "PROVED": "[bold green]PROVED (Z3)[/bold green]",
            "CLOSED_DIFF": "[bold green]CLOSED (3000 diff)[/bold green]",
            "PASS": "[bold green]PASS (AST)[/bold green]",
            "NOT_APPLICABLE": "[dim]N/A (non-PXB)[/dim]",
            "MODEL_ONLY": "[yellow]MODEL_ONLY (non-gating)[/yellow]",
            "INCONCLUSIVE_NO_Z3": "[yellow]INCONCLUSIVE (no Z3)[/yellow]",
            "INCONCLUSIVE_MODEL_MISMATCH": "[bold yellow]INCONCLUSIVE (MODEL)[/bold yellow]",
            "INCONCLUSIVE_TIMEOUT": "[bold red]INCONCLUSIVE (TIMEOUT)[/bold red]",
            "INCONCLUSIVE_PARSE_ERROR": "[bold red]INCONCLUSIVE (PARSE)[/bold red]",
            "INCONCLUSIVE_MISSING_FILE": "[bold red]INCONCLUSIVE (MISSING)[/bold red]",
            "VIOLATION": "[bold red]VIOLATION[/bold red]",
        }
        for cl in report.clauses:
            verdict = verdict_styles.get(
                cl.verdict,
                "[bold green]PASS[/bold green]" if cl.passed else "[bold red]VIOLATION[/bold red]",
            )
            if cl.method == "z3_smt2":
                scope_str = "symbolic"
            elif cl.method == "ast_exact_eval":
                scope_str = "exact AST"
            elif cl.method in ("seeded_diff_3000", "compiled_cpp_diff_3000"):
                scope_str = f"{cl.explored_states} trials"
            else:
                scope_str = f"{cl.explored_states} states"
            notes = "\n".join(cl.anchored_sites) if cl.anchored_sites else (cl.detail or "-")
            table.add_row(
                cl.clause_id,
                cl.pillar,
                cl.method,
                scope_str,
                verdict,
                markup_escape(notes),
            )
        console.print(table)
        if report.contract_sha256:
            console.print(
                f"[dim]Contract SHA256: {report.contract_sha256[:16]} "
                f"| Tree SHA256: {report.target_tree_sha256[:16]} "
                f"| {markup_escape(report.z3_version or 'z3=off')}[/dim]"
            )
        if report.weakest_link:
            console.print(f"[dim]Weakest link: {markup_escape(report.weakest_link)}[/dim]")

        if calibrate:
            cal = calibrate_formal_mutations(target_dir)
            mtable = Table(
                title=(
                    f"vstack Source-Mutation Anti-Vacuity Gate "
                    f"(killed {cal.killed_mutants}/{cal.total_mutants}, kill_rate={cal.kill_rate:.0%})"
                ),
                show_lines=True,
            )
            mtable.add_column("Mutant ID", style="yellow", no_wrap=True)
            mtable.add_column("Expected Clause", style="cyan", no_wrap=True)
            mtable.add_column("Verdict", justify="center", no_wrap=True)
            mtable.add_column("Killed?", justify="center", no_wrap=True)
            mtable.add_column("Counterexample / Witness")
            for row in cal.rows:
                status = "[bold green]KILLED[/bold green]" if row.killed else "[bold red]SURVIVED[/bold red]"
                mtable.add_row(
                    row.mutant_id,
                    row.expected_clause,
                    row.model_verdict,
                    status,
                    markup_escape((row.witness or "-")[:110]),
                )
            console.print(mtable)

            if cal.historical_rows:
                htable = Table(
                    title=(
                        f"Historical Candidate Agreement "
                        f"(matched {cal.historical_matched}/{cal.historical_checked})"
                    ),
                    show_lines=True,
                )
                htable.add_column("Candidate", style="cyan", no_wrap=True)
                htable.add_column("Expected", justify="center", no_wrap=True)
                htable.add_column("Actual", justify="center", no_wrap=True)
                htable.add_column("Match", justify="center", no_wrap=True)
                htable.add_column("Historical Ground Truth / Witness")
                for hrow in cal.historical_rows:
                    exp_s = "PASS" if hrow.expected_pass else "REJECT"
                    act_s = "PASS" if hrow.actual_pass else "REJECT"
                    m_s = "[bold green]OK[/bold green]" if hrow.matched_expectation else "[bold red]MISMATCH[/bold red]"
                    summary_note = hrow.witness or hrow.historical_note
                    htable.add_row(
                        hrow.candidate_id,
                        exp_s,
                        act_s,
                        m_s,
                        markup_escape(summary_note[:110]),
                    )
                console.print(htable)

            if not cal.passed:
                raise typer.Exit(code=1)


    @app.command("xengine-init-hw")
    def xengine_init_hw_cmd(
        host: str | None = typer.Option(None, "--host", envvar="EVOLITH_XENGINE_HOST"),
        user: str | None = typer.Option(None, "--user", envvar="EVOLITH_XENGINE_USER"),
        preset: str | None = typer.Option(
            None,
            "--preset",
            help="Optional built-in hardware profile preset instead of live SSH probe.",
        ),
        prefer_pp2: bool = typer.Option(
            True,
            "--prefer-pp2/--prefer-tp8",
            help="Prefer intra-socket PP=2 x TP=4 on dual-NUMA 8-GPU PCIe hosts.",
        ),
    ) -> None:
        """Probe remote GPU topology (or select a preset) and write hardware-profile.json."""
        from evolith.xengine.hardware import resolve_hardware_profile
        from evolith.xengine.remote import XEngineRemoteRunner

        out_path = Path.cwd() / ".evolith/xengine-rsi/hardware-profile.json"
        if preset:
            profile = resolve_hardware_profile(preset)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        else:
            task = _build_xengine_task(
                source="../XEngine",
                host=host,
                user=user,
                model_dir=None,
                rustup_root=None,
                baseline_sha=None,
                propose_only=False,
                extra_fields={},
            )
            profile = XEngineRemoteRunner(task).probe_hardware(
                prefer_pp2_on_dual_socket_pcie=prefer_pp2
            )
        console.print(
            Panel(
                markup_escape(profile.model_dump_json(indent=2)),
                title=f"HardwareProfile Ready: {markup_escape(profile.profile_id)}",
                border_style="green",
            )
        )


    @app.command("xengine-trace-check")
    def xengine_trace_check_cmd(
        parity: str = typer.Option(..., "--parity", "-p", help="Path to runtime parity JSON."),
        metrics: str | None = typer.Option(None, "--metrics", "-m", help="Optional benchmark metrics JSON."),
        allow_unexposed_schedule: bool = typer.Option(
            False, "--allow-unexposed-schedule", help="Skip chunked_schedule exposure requirement."
        ),
    ) -> None:
        """Run vstack Layer-3 runtime trace conformance check on GPU parity & benchmark JSONs."""
        from evolith.xengine.trace_conformance import (
            TraceConformanceError,
            verify_trace_conformance,
        )

        p_path = Path(parity).expanduser().resolve()
        m_path = Path(metrics).expanduser().resolve() if metrics else None
        try:
            rep = verify_trace_conformance(
                p_path,
                m_path,
                require_schedule_exposure=not allow_unexposed_schedule,
                raise_on_failure=True,
            )
        except TraceConformanceError as exc:
            console.print(f"[bold red]TRACE CONFORMANCE FAILED[/bold red]: {markup_escape(str(exc))}")
            raise typer.Exit(code=1) from None

        table = Table(title=f"vstack Runtime Trace Conformance [{rep.gate_verdict}]", show_lines=True)
        table.add_column("Clause ID", style="cyan", no_wrap=True)
        table.add_column("Pillar", style="magenta", no_wrap=True)
        table.add_column("Verdict", justify="center", no_wrap=True)
        table.add_column("Detail")
        for cl in rep.clauses:
            table.add_row(
                cl.clause_id,
                cl.pillar,
                f"[bold green]{cl.verdict}[/bold green]",
                markup_escape(cl.detail or "-"),
            )
        console.print(table)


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

        upstream_sha = _detect_local_upstream_sha()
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

        prev = previous_sha.strip() or (_detect_local_upstream_sha() or "")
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

    @app.command("xengine-audit-exec")
    def xengine_audit_exec_cmd(
        audit_json: Path = typer.Argument(
            ...,
            exists=True,
            dir_okay=False,
            help="Path to a xengine.exec_audit.v1 JSON report emitted by XENGINE_EXEC_AUDIT_PATH.",
        ),
        out_json: Path | None = typer.Option(
            None,
            "--out",
            help="Optional path to write the structured dispatch & fallback audit summary JSON.",
        ),
    ) -> None:
        """Audit a live xengine execution-path report via Evolith's audit_operator_dispatch."""
        import json

        from evolith.xengine.policy_pipeline import audit_xengine_execution_path

        payload = json.loads(audit_json.read_text(encoding="utf-8"))
        summary, obs = audit_xengine_execution_path(payload)

        table = Table(title="xengine Execution-Path Audit")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Dispatch Hit Rate", f"{summary.dispatch_report.hit_rate:.1%} ({summary.dispatch_report.optimal_hits}/{summary.dispatch_report.total_audited_ops})")
        table.add_row("CUDA Graph Hit Rate", f"{summary.graph_hit_rate:.1%} (eager fallbacks: {summary.eager_fallbacks})")
        table.add_row("Bypassed Optimizations", str(len(summary.bypassed_optimizations)))
        table.add_row("Policy Applied", str(summary.policy_applied))
        if summary.policy_fallback_reason:
            table.add_row("Policy Fallback Reason", markup_escape(summary.policy_fallback_reason))
        if summary.derived_bottleneck_keys:
            table.add_row("Derived Bottlenecks", ", ".join(summary.derived_bottleneck_keys))
        console.print(table)

        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps(
                    {
                        "summary": summary.model_dump(mode="json"),
                        "observations": [
                            {
                                "bottleneck_key": o.bottleneck_key,
                                "measured_cost_share": o.measured_cost_share,
                                "evidence": o.evidence,
                            }
                            for o in obs
                        ],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    @app.command("xengine-synthesize-policy")
    def xengine_synthesize_policy_cmd(
        spec_json: Path = typer.Option(
            ...,
            "--spec",
            exists=True,
            dir_okay=False,
            help="JSON spec containing fingerprint, base_policy, op_measurements, incumbent_by_op, and optional regimes/entries.",
        ),
        output_path: Path = typer.Option(
            ...,
            "--out",
            help="Destination path for the fingerprinted xengine.policy.v1 JSON artifact.",
        ),
    ) -> None:
        """Synthesize a fingerprinted piecewise xengine.policy.v1 artifact via MultiRegimeLedger + PiecewisePolicySynthesizer."""
        import json

        from evolith.core.regime import (
            BackendCellMeasurement,
            RegimeOperatorShare,
            WorkloadRegime,
        )
        from evolith.core.topology import PrecisionTrack
        from evolith.xengine.policy_pipeline import (
            PolicyFingerprintSpec,
            rank_multi_regime_workload,
            synthesize_xengine_policy_artifact,
            write_xengine_policy_artifact,
        )

        spec = json.loads(spec_json.read_text(encoding="utf-8"))
        fp = PolicyFingerprintSpec.model_validate(spec["fingerprint"])
        op_meas = {
            op: [BackendCellMeasurement.model_validate(m) for m in items]
            for op, items in spec.get("op_measurements", {}).items()
        }
        ranked_targets = []
        if spec.get("regimes") and spec.get("entries"):
            regimes = [WorkloadRegime.model_validate(r) for r in spec["regimes"]]
            entries = [RegimeOperatorShare.model_validate(e) for e in spec["entries"]]
            mr_summary, _ = rank_multi_regime_workload(regimes, entries)
            ranked_targets = mr_summary.supported_targets

        track = PrecisionTrack(str(spec.get("allowed_track", "lossless")))
        artifact, plans = synthesize_xengine_policy_artifact(
            policy_id=str(spec.get("policy_id", "evolith-synthesized")),
            target_backend=str(spec.get("target_backend", "sail")),
            fingerprint=fp,
            base_policy=spec.get("base_policy", {}),
            op_measurements=op_meas,
            incumbent_by_op=spec.get("incumbent_by_op", {}),
            allowed_track=track,
            min_speedup_guardband=float(spec.get("min_speedup_guardband", 1.015)),
            max_vram_used_mib=spec.get("max_vram_used_mib"),
            max_p99_itl_ms=spec.get("max_p99_itl_ms"),
            max_ttft_ms=spec.get("max_ttft_ms"),
            ranked_targets=ranked_targets,
        )
        written = write_xengine_policy_artifact(artifact, output_path)
        console.print(
            f"[green]Synthesized fingerprinted policy[/green] `{artifact['policy_id']}` -> {written} "
            f"(ops={len(plans)}, piecewise_rules={len(artifact['piecewise_rules'])})"
        )

    @app.command("xengine-skill-packs")
    def xengine_skill_packs_cmd(
        show: str | None = typer.Option(
            None,
            "--show",
            help="Show full APC prompt digest for a specific Hardware Skill Pack or arch alias.",
        ),
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Project root searched for optional drop-in `hardware_packs/*/pack.json` plugins.",
        ),
    ) -> None:
        """List built-in and drop-in multi-hardware Skill Packs (P2)."""
        from evolith.hardware import (
            format_skill_pack_prompt,
            list_skill_packs,
            resolve_skill_pack,
        )

        root = project_root.expanduser().resolve()
        if show:
            pack = resolve_skill_pack(show, project_root=root)
            if pack is None:
                raise typer.BadParameter(f"Unknown hardware skill pack or alias: {show}")
            console.print(Panel(format_skill_pack_prompt(pack), title=pack.pack_id))
            return

        table = Table(title="Evolith Hardware Skill Packs")
        table.add_column("Pack ID", style="cyan")
        table.add_column("Vendor")
        table.add_column("Kernel Dir")
        table.add_column("Guards")
        table.add_column("Source")
        for pack in list_skill_packs(project_root=root):
            table.add_row(
                pack.pack_id,
                pack.vendor,
                pack.kernel_backend_dir,
                ", ".join(pack.extra_guard_rules) or "-",
                pack.source,
            )
        console.print(table)

    @app.command("xengine-distill")
    def xengine_distill_cmd(
        state_dir: Path = typer.Option(
            Path(".evolith/xengine-rsi"),
            "--state-dir",
            help="State directory containing `archive.sqlite3`, `knowledge/`, and `distilled_redteam_guards.json`.",
        ),
        scout_json: Path | None = typer.Option(
            None,
            "--scout-json",
            exists=True,
            dir_okay=False,
            help="Optional Stage-1 GPU Scout JSON telemetry to distill into `FactLedger`.",
        ),
        guard_spec_json: Path | None = typer.Option(
            None,
            "--guard-spec",
            exists=True,
            dir_okay=False,
            help="Optional JSON file containing a `DeclarativeGuardSpec` (or list of specs) to evaluate for promotion.",
        ),
        gpu_arch: str = typer.Option(
            "sm120",
            "--arch",
            help="Hardware architecture tag for distilled facts.",
        ),
        interconnect: str = typer.Option(
            "",
            "--interconnect",
            help="Optional interconnect tag for invalidation fingerprinting.",
        ),
        runtime_tag: list[str] = typer.Option(
            [],
            "--runtime-tag",
            help="Repeatable `KEY=VALUE` stack version tag (e.g. `triton=3.7.1`, `vllm=0.31.0`) for freshness fingerprinting.",
        ),
        compact_epoch: bool = typer.Option(
            False,
            "--compact-epoch",
            help="Compact `session_delta.jsonl` into a new `frozen_snapshot.json` APC epoch.",
        ),
        export_pack: Path | None = typer.Option(
            None,
            "--export-pack",
            help="Optional `<repo>/knowledge_packs/<arch>` directory to export sanitized facts and guards.",
        ),
        out_json: Path | None = typer.Option(
            None,
            "--out",
            help="Optional output path for the structured distillation receipt JSON.",
        ),
    ) -> None:
        """Run controlled second-order knowledge & declarative guard distillation (Ring-1 & Ring-2)."""
        import hashlib
        import json

        from evolith.core.envelope import (
            save_capability_unlock_rfcs,
            synthesize_capability_unlock_rfcs,
        )
        from evolith.core.guard_dsl import DeclarativeGuardSpec
        from evolith.core.knowledge import (
            FactLedger,
            InvalidationFingerprint,
            distill_facts_from_scout_telemetry,
        )
        from evolith.core.knowledge_packs import (
            export_facts_to_knowledge_pack,
            export_guards_to_knowledge_pack,
        )
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.gate_promoter import run_evening_gate_promotion

        sdir = state_dir.expanduser().resolve()
        sdir.mkdir(parents=True, exist_ok=True)
        ledger = FactLedger(sdir / "knowledge")
        parsed_tags: dict[str, str] = {}
        for raw_tag in runtime_tag:
            if "=" in raw_tag:
                tk, tv = raw_tag.split("=", 1)
                if tk.strip() and tv.strip():
                    parsed_tags[tk.strip()] = tv.strip()
        fp = InvalidationFingerprint(
            gpu_arch=gpu_arch,
            interconnect=interconnect,
            runtime_tags=parsed_tags,
        )

        ingested_scout_ids: list[str] = []
        if scout_json is not None:
            raw_bytes = scout_json.read_bytes()
            ev_sha = hashlib.sha256(raw_bytes).hexdigest()
            payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            facts = distill_facts_from_scout_telemetry(
                payload,
                evidence_sha256=ev_sha,
                candidate_id=scout_json.stem,
                fingerprint=fp,
            )
            added = ledger.append_session_facts(facts)
            ingested_scout_ids = [f.fact_id for f in added]

        extra_specs: list[DeclarativeGuardSpec] = []
        if guard_spec_json is not None:
            raw_spec = json.loads(guard_spec_json.read_text(encoding="utf-8"))
            items = raw_spec if isinstance(raw_spec, list) else [raw_spec]
            extra_specs = [DeclarativeGuardSpec.model_validate(item) for item in items]

        db_path = sdir / "archive.sqlite3"
        promo_dict: dict[str, object] | None = None
        promoted_ids: tuple[str, ...] = ()
        superseded_subjs: tuple[str, ...] = ()
        rfc_dicts: list[dict[str, object]] = []
        if db_path.is_file() or extra_specs:
            with XEngineArchive(db_path) as archive:
                upstream_dir = Path.cwd() / "targets/xengine/upstream"
                promo = run_evening_gate_promotion(
                    archive,
                    registry_path=sdir / "distilled_redteam_guards.json",
                    report_path=sdir / "evening-gate-promotion-report.json",
                    upstream_dir=upstream_dir if upstream_dir.is_dir() else None,
                    extra_candidates=extra_specs,
                )
                promo_dict = promo.model_dump(mode="json")
                promoted_ids = promo.promoted_rule_ids
                superseded_subjs = promo.superseded_fact_subjects
                rfcs = synthesize_capability_unlock_rfcs(archive.list_envelope_gaps())
                if rfcs:
                    save_capability_unlock_rfcs(
                        rfcs, sdir / "capability-unlock-rfcs.json"
                    )
                    rfc_dicts = [r.model_dump(mode="json") for r in rfcs]

        compaction_dict: dict[str, object] | None = None
        if compact_epoch:
            comp = ledger.compact_epoch(
                promoted_guard_ids=promoted_ids,
                superseded_subjects=superseded_subjs,
            )
            (sdir / "knowledge-compaction-report.json").write_text(
                comp.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            compaction_dict = comp.model_dump(mode="json")

        exported_pack_dir: str | None = None
        if export_pack is not None:
            pdir = export_pack.expanduser().resolve()
            all_facts = (*ledger.load_frozen_snapshot().facts, *ledger.load_session_deltas())
            local_guards_path = sdir / "distilled_redteam_guards.json"
            exported_guards: tuple[DeclarativeGuardSpec, ...] = ()
            if local_guards_path.is_file():
                from evolith.core.guard_dsl import load_distilled_guards

                exported_guards = load_distilled_guards(local_guards_path).guards
                export_guards_to_knowledge_pack(exported_guards, pdir)
            if all_facts:
                export_facts_to_knowledge_pack(
                    all_facts, pdir, active_guards=exported_guards
                )
            exported_pack_dir = str(pdir)

        receipt = {
            "state_dir": str(sdir),
            "distilled_scout_fact_ids": ingested_scout_ids,
            "frozen_fact_count": len(ledger.load_frozen_snapshot().facts),
            "session_delta_count": len(ledger.load_session_deltas()),
            "guard_promotion": promo_dict,
            "epoch_compaction": compaction_dict,
            "capability_unlock_rfcs": rfc_dicts,
            "exported_pack_dir": exported_pack_dir,
        }
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        console.print_json(json.dumps(receipt))

    @app.command("xengine-knowledge-roi")
    def xengine_knowledge_roi_cmd(
        state_dir: Path = typer.Option(
            Path(".evolith/xengine-rsi"),
            "--state-dir",
            help="State directory containing `archive.sqlite3`.",
        ),
        min_injections_for_dead: int = typer.Option(
            20,
            "--min-dead-injections",
            min=1,
            help="Injection threshold with zero accepted outcomes to flag a capsule as dead.",
        ),
    ) -> None:
        """Report Knowledge ROI telemetry (capsule injections/wins, dead facts, and Ring-1 guard blocks)."""
        import json

        from evolith.xengine.archive import XEngineArchive

        db_path = state_dir.expanduser().resolve() / "archive.sqlite3"
        if not db_path.is_file():
            console.print_json(json.dumps({"facts": [], "guards": [], "dead_fact_ids": []}))
            return
        with XEngineArchive(db_path) as archive:
            roi = archive.list_knowledge_roi(
                min_injections_for_dead=min_injections_for_dead
            )
        console.print_json(json.dumps(roi))

    @app.command("xengine-decode-partitions")
    def decode_partitions_cmd(
        measurements: Path = typer.Option(..., exists=True, dir_okay=False),
        output: Path = typer.Option(...),
    ) -> None:
        """Propose decode row partitions for observed sizes without promoting a policy."""
        import json

        from evolith.xengine.decode_partitions import propose_partitions

        report = propose_partitions(measurements)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)

    @app.command("xengine-screen-tactics")
    def screen_tactics_cmd(
        measurements: Path = typer.Option(..., exists=True, dir_okay=False),
        output: Path = typer.Option(...),
    ) -> None:
        """Screen matched GEMM timings by exact shape for follow-up experiments."""
        import json

        from evolith.xengine.tactic_screen import screen_tactics

        report = screen_tactics(measurements)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)

    @app.command("xengine-screen-bursts")
    def screen_bursts_cmd(
        observations: Path = typer.Option(..., exists=True, dir_okay=False),
        output: Path = typer.Option(...),
    ) -> None:
        """Screen idle-gap trials from request arrival offsets and prefill counts."""
        import json

        from evolith.xengine.burst_screen import screen_bursts

        report = screen_bursts(observations)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)

    @app.command("xengine-rank-kernels")
    def rank_kernels_cmd(
        events: Path = typer.Option(..., exists=True, dir_okay=False),
        steps: int = typer.Option(..., min=1),
        rank: int = typer.Option(..., min=0),
        regime: str = typer.Option(...),
        output: Path = typer.Option(...),
    ) -> None:
        """Rank [symbol, duration_us] device events for one sampled workload."""
        import json

        from evolith.xengine.kernel_observation import rank_kernel_events

        report = rank_kernel_events(events, steps=steps, rank=rank, regime=regime)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)

    @app.command("xengine-shadow-policy")
    def shadow_policy_cmd(
        portfolio: Path = typer.Option(..., exists=True),
        windows: Path = typer.Option(..., exists=True),
        output: Path = typer.Option(...),
        holdout: Path | None = typer.Option(None, exists=True),
    ) -> None:
        """Score paired forecasts offline and optionally audit independent switch outcomes."""
        from evolith.xengine.shadow_policy import shadow_report, write_shadow_report

        write_shadow_report(output, shadow_report(portfolio, windows, holdout))

    @app.command("xengine-calibrate-shadow")
    def xengine_calibrate_shadow_cmd(
        shadow_jsonl: Path = typer.Option(
            ...,
            "--shadow-jsonl",
            exists=True,
            dir_okay=False,
            help="Sanitized Nebula shadow request shape JSONL (`cached_len`, `uncached_len`, `output_len`, `concurrency`).",
        ),
        backport_kernel: str = typer.Option(
            "",
            "--backport-kernel",
            help="Optional verified kernel name to emit a fail-closed `vllm` backport manifest.",
        ),
        source_relpath: str = typer.Option(
            "",
            "--source-relpath",
            help="Source relative path for `--backport-kernel`.",
        ),
        verified_speedup_pct: float = typer.Option(
            0.0,
            "--verified-speedup-pct",
            help="Verified percentage speedup vs incumbent for `--backport-kernel`.",
        ),
    ) -> None:
        """Synthesize dynamic 32K-128K `verify_tiers` from sanitized shadow traffic (`INF-4`)."""
        from dataclasses import asdict
        import json

        from evolith.xengine.shadow_calibration import (
            ShadowRequestSample,
            build_vllm_backport_manifest,
            synthesize_agent_verify_tiers,
        )

        samples: list[ShadowRequestSample] = []
        for raw_line in shadow_jsonl.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            samples.append(
                ShadowRequestSample(
                    cached_len=int(obj["cached_len"]),
                    uncached_len=int(obj["uncached_len"]),
                    output_len=int(obj["output_len"]),
                    concurrency=int(obj["concurrency"]),
                )
            )
        tiers, summary = synthesize_agent_verify_tiers(samples)
        out: dict[str, object] = {
            "verify_tiers": tiers,
            "summary": asdict(summary),
        }
        if backport_kernel.strip():
            out["vllm_backport_manifest"] = build_vllm_backport_manifest(
                kernel_name=backport_kernel.strip(),
                source_relpath=source_relpath.strip(),
                verified_speedup_pct=verified_speedup_pct,
            )
        console.print_json(json.dumps(out))

    @app.command("xengine-rank-topologies")
    def xengine_rank_topologies_cmd(
        phase: str = typer.Option("prefill", "--phase", help="`prefill` or `decode`."),
        batch_tokens: int = typer.Option(8192, "--batch-tokens", help="Total batch tokens."),
        microbatches: int = typer.Option(4, "--microbatches", help="Pipeline microbatches."),
    ) -> None:
        """Rank SM120 parallel topology seeds (`TP=8`, `EP=2xTP=4`, `PP=2xTP=4`) (`INF-1`)."""
        from dataclasses import asdict
        import json
        from typing import cast, Literal

        from evolith.xengine.perf_model import rank_parallel_topology_seeds

        norm_phase = phase.strip().lower()
        if norm_phase not in {"prefill", "decode"}:
            raise typer.BadParameter("`--phase` must be `prefill` or `decode`")
        ranked = rank_parallel_topology_seeds(
            phase=cast(Literal["prefill", "decode"], norm_phase),
            batch_tokens=batch_tokens,
            microbatches=microbatches,
        )
        console.print_json(json.dumps([asdict(r) for r in ranked]))

    @app.command("xengine-audit-graph")
    def xengine_audit_graph_cmd(
        trace_json: Path | None = typer.Option(
            None, "--trace-json", help="Optional Kineto Chrome trace JSON file."
        ),
        source_py: Path | None = typer.Option(
            None, "--source-py", help="Optional Python source file to AST-scan for graph breaks."
        ),
        min_coverage: float = typer.Option(
            0.85, "--min-coverage", min=0.0, max=1.0, help="Minimum required CUDA Graph coverage."
        ),
    ) -> None:
        """Audit Kineto CUDA Graph coverage and/or Python AST graph-break culprits (`P2-2`)."""
        import json

        from evolith.core.graph_coverage import (
            analyze_kineto_graph_coverage,
            scan_source_graph_breaks,
        )

        if trace_json is None and source_py is None:
            raise typer.BadParameter("Provide `--trace-json` and/or `--source-py`")
        payload: dict[str, object] = {}
        if trace_json is not None:
            raw_trace = json.loads(trace_json.read_text(encoding="utf-8"))
            payload["trace_coverage"] = analyze_kineto_graph_coverage(
                raw_trace, min_required_coverage=min_coverage
            ).model_dump(mode="json")
        if source_py is not None:
            src_events = scan_source_graph_breaks(
                source_py.read_text(encoding="utf-8"), file_path=str(source_py)
            )
            payload["source_breaks"] = [e.model_dump(mode="json") for e in src_events]
        console.print_json(json.dumps(payload))

    @app.command("xengine-export-backport")
    def xengine_export_backport_cmd(
        candidate_id: str = typer.Argument(..., help="Accepted lossless kernel candidate ID."),
        target_engine: str = typer.Option(
            "vllm", "--target", help="Target engine (`vllm` or `sglang`)."
        ),
        gpu_arch: str = typer.Option("sm120", "--gpu-arch", help="Target GPU arch tag."),
        output_dir: Path | None = typer.Option(
            None, "--output", help="Optional directory to write manifest, patch, and adapter stub."
        ),
        ptx_path: Path | None = typer.Option(
            None, "--ptx-path", help="Optional compiled `.ptx` artifact to formally audit and bind."
        ),
        tensorlean_proof_dir: Path | None = typer.Option(
            None, "--tensorlean-proof-dir", help="Optional TensorLean proof bundle (`Goal.lean`)."
        ),
        lake_build: bool = typer.Option(
            False, "--lake-build", help="Run mechanized Lean 4 `lake build` when verifying proof."
        ),
        hw_profile: str | None = typer.Option(None, "--hw-profile"),
    ) -> None:
        """Export an accepted lossless xengine kernel candidate into a vLLM/SGLang backport bundle (`P2-3`)."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.backport import (
            BackportTargetEngine,
            export_verified_kernel_backport,
        )

        task = _build_xengine_task(
            source=None,
            host=None,
            user=None,
            model_dir=None,
            rustup_root=None,
            baseline_sha=None,
            propose_only=True,
            extra_fields={"hardware_profile": hw_profile},
        )
        engine_enum = BackportTargetEngine(target_engine.strip().lower())
        with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
            bundle = export_verified_kernel_backport(
                archive,
                candidate_id,
                target_engine=engine_enum,
                gpu_arch=gpu_arch,
                output_dir=output_dir,
                ptx_path=ptx_path,
                tensorlean_proof_dir=tensorlean_proof_dir,
                run_lake_build=lake_build,
            )
        console.print_json(bundle.model_dump_json())

    @app.command("xengine-audit-ptx")
    def xengine_audit_ptx_cmd(
        ptx_path: Path = typer.Argument(..., help="Compiled NVIDIA `.ptx` assembly file to audit."),
        proof_dir: Path | None = typer.Option(
            None, "--proof-dir", help="Optional TensorLean proof directory (`Goal.lean`) to verify."
        ),
        emit_spec_for_template: str | None = typer.Option(
            None,
            "--emit-spec-template",
            help="Optional builtin DSL template ID (`sm120_decode_epilogue_triton`, etc.) to emit Lean 4 spec.",
        ),
        lake_build: bool = typer.Option(
            False, "--lake-build", help="Invoke `lake build` on `--proof-dir` when Lean 4 is installed."
        ),
        max_row_bound: int = typer.Option(
            4_194_304, "--max-row-bound", help="Proved host precondition upper bound on grid/row index."
        ),
        max_stride_bound: int = typer.Option(
            1_048_576, "--max-stride-bound", help="Proved host precondition upper bound on tensor stride."
        ),
        no_z3: bool = typer.Option(
            False, "--no-z3", help="Disable Z3 QF_BV counterexample synthesis and use analytical fallback."
        ),
        fail_closed_unmodeled: bool = typer.Option(
            False,
            "--fail-closed-unmodeled",
            help="Refuse unmodeled PTX opcodes/directives by name ([Evolith-PTX-09], Lachesis SURFACE.md).",
        ),
        require_explicit_fp_rounding: bool = typer.Option(
            False,
            "--require-explicit-fp-rounding",
            help="Require explicit .rn/.rz/.rm/.rp modifiers and reject constant-folded .approx / global FP atomics ([Evolith-PTX-10/12]).",
        ),
        allowed_output_param: list[str] | None = typer.Option(
            None,
            "--allowed-output-param",
            help="Repeatable output `.param` (or `param+offset`) name enforcing static write-set confinement ([Evolith-PTX-13]).",
        ),
        audit_formal_surface: bool = typer.Option(
            False,
            "--audit-formal-surface",
            help="Include machine-audited `FORMAL_SURFACE_LEDGER` completeness verdict ([Evolith-Surf-01]).",
        ),
    ) -> None:
        """Audit compiled NVIDIA PTX for 32-bit global offset overflows, sync hazards & TensorLean proofs."""
        import hashlib
        import json

        from evolith.core.dsl_templates import BUILTIN_KERNEL_DSL_TEMPLATES
        from evolith.formal.ptx_safety import audit_ptx_safety
        from evolith.formal.surface import audit_formal_surface_completeness
        from evolith.formal.tensorlean import (
            TensorLeanFiveTupleSpec,
            emit_tensorlean_spec_module,
            verify_tensorlean_proof_bundle,
        )

        if not ptx_path.is_file():
            raise typer.BadParameter(f"PTX file not found: {ptx_path}")
        ptx_bytes = ptx_path.read_bytes()
        ptx_sha = hashlib.sha256(ptx_bytes).hexdigest()
        ptx_report = audit_ptx_safety(
            ptx_bytes.decode("utf-8", errors="replace"),
            use_z3=(not no_z3),
            max_row_bound=max_row_bound,
            max_stride_bound=max_stride_bound,
            fail_closed_unmodeled=fail_closed_unmodeled,
            require_explicit_fp_rounding=require_explicit_fp_rounding,
            allowed_output_params=allowed_output_param,
        )
        payload: dict[str, object] = {
            "ptx_path": str(ptx_path),
            "ptx_sha256": ptx_sha,
            "ptx_safety": ptx_report.model_dump(mode="json"),
        }
        overall_ok = ptx_report.passed

        if audit_formal_surface:
            surf_rep = audit_formal_surface_completeness()
            payload["formal_surface"] = surf_rep.model_dump(mode="json")
            overall_ok = overall_ok and surf_rep.passed

        if emit_spec_for_template:
            if emit_spec_for_template not in BUILTIN_KERNEL_DSL_TEMPLATES:
                raise typer.BadParameter(
                    f"Unknown DSL template `{emit_spec_for_template}`; "
                    f"choices: {sorted(BUILTIN_KERNEL_DSL_TEMPLATES)}"
                )
            tmpl = BUILTIN_KERNEL_DSL_TEMPLATES[emit_spec_for_template]
            spec = TensorLeanFiveTupleSpec(
                spec_id=tmpl.template_id,
                in_type_decl="Tensor ℝ [M, N]",
                out_type_decl="Tensor ℝ [M, N]",
            )
            payload["emitted_lean4_spec"] = emit_tensorlean_spec_module(spec, dsl_template=tmpl)
            payload["ring0_math_sha256"] = spec.compute_ring0_math_sha256()

        if proof_dir is not None:
            tl_report = verify_tensorlean_proof_bundle(
                proof_dir,
                expected_ptx_sha256=ptx_sha,
                run_lake_build=lake_build,
            )
            payload["tensorlean_proof"] = tl_report.model_dump(mode="json")
            overall_ok = overall_ok and tl_report.passed

        payload["passed"] = overall_ok
        console.print_json(json.dumps(payload))
        if not overall_ok:
            raise typer.Exit(code=1)

    @app.command("xengine-build-kernel-audit")
    def xengine_build_kernel_audit_cmd(
        incumbent_source: Path = typer.Option(
            ...,
            "--incumbent-source",
            help="Path to the frozen incumbent `@triton.jit` Python source file.",
        ),
        candidate_source: Path = typer.Option(
            ...,
            "--candidate-source",
            help="Path to the candidate `@triton.jit` Python source file.",
        ),
        ptx_path: Path | None = typer.Option(
            None,
            "--ptx-path",
            help="Compiled `.ptx` file or Triton cache directory containing compiled `.ptx` specializations.",
        ),
        kernel_name: str | None = typer.Option(
            None,
            "--kernel-name",
            help="Explicit `@triton.jit` entrypoint function name (required when module defines >1 root kernel).",
        ),
        trusted_output_arg: list[str] | None = typer.Option(
            None,
            "--trusted-output-arg",
            help="Repeatable writable pointer argument name bound strictly to the frozen incumbent ABI signature.",
        ),
        allowed_output_param: list[str] | None = typer.Option(
            None,
            "--allowed-output-param",
            help="Repeatable canonical PTX `.param` (or `param+offset`) write-confinement grant ([Evolith-PTX-13]).",
        ),
        output_dtype: str = typer.Option(
            "bf16",
            "--output-dtype",
            help="Target kernel output storage dtype (`bf16`, `fp16`, `fp32`, etc.).",
        ),
        max_reduction_depth: int = typer.Option(
            8192,
            "--max-reduction-depth",
            help="Trusted upper bound on reduction summand/split count.",
        ),
        measurements_json: Path | None = typer.Option(
            None,
            "--measurements-json",
            help="Optional JSON file containing `samples`, `observed_max_abs_drift`, `magnitude_sum`, `fa4_row_checks`, `adam_checks`, or `sealkv_merge_checks`.",
        ),
        output_gate_json: Path | None = typer.Option(
            None,
            "--output-gate-json",
            help="Optional fresh output file path to write the sealed `gate_payload` JSON for hot-prescreen / parity.",
        ),
        allow_missing_ptx: bool = typer.Option(
            False,
            "--allow-missing-ptx",
            help="Allow AST-only extraction when no compiled `.ptx` exists yet (still fails closed if inline asm is used).",
        ),
        fail_closed_unmodeled: bool = typer.Option(
            False,
            "--fail-closed-unmodeled",
            help="Refuse unmodeled PTX opcodes/directives by name ([Evolith-PTX-09]).",
        ),
        require_explicit_fp_rounding: bool = typer.Option(
            False,
            "--require-explicit-fp-rounding",
            help="Require explicit FP rounding modifiers and reject constant-folded `.approx` / FP atomics ([Evolith-PTX-10/12]).",
        ),
    ) -> None:
        """Auto-extract Triton reduction layout, cross-validate compiled PTX, and emit a sealed gate payload."""
        import json

        from evolith.formal.triton_audit import build_triton_evolution_audit_bundle

        if not incumbent_source.is_file():
            raise typer.BadParameter(f"Incumbent source file not found: {incumbent_source}")
        if not candidate_source.is_file():
            raise typer.BadParameter(f"Candidate source file not found: {candidate_source}")
        if output_gate_json is not None and output_gate_json.exists():
            raise typer.BadParameter(
                f"Refusing to overwrite existing gate payload file: {output_gate_json}"
            )

        samples = None
        obs_drift = None
        mag_sum = None
        adam_checks = None
        fa4_checks = None
        sealkv_checks = None
        if measurements_json is not None:
            if not measurements_json.is_file():
                raise typer.BadParameter(f"Measurements JSON file not found: {measurements_json}")
            try:
                m_data = json.loads(measurements_json.read_text(encoding="utf-8"))
            except ValueError as exc:
                raise typer.BadParameter(f"Malformed JSON in `--measurements-json`: {exc}") from exc
            if not isinstance(m_data, dict):
                raise typer.BadParameter("`--measurements-json` must contain a JSON object")
            if m_data.get("samples") is not None:
                samples = m_data["samples"]
            if m_data.get("observed_max_abs_drift") is not None:
                obs_drift = m_data["observed_max_abs_drift"]
            if m_data.get("magnitude_sum") is not None:
                mag_sum = m_data["magnitude_sum"]
            if "adam_checks" in m_data:
                adam_checks = m_data["adam_checks"]
                if not isinstance(adam_checks, list):
                    raise typer.BadParameter("`adam_checks` must be a list")
            if "fa4_row_checks" in m_data:
                fa4_checks = m_data["fa4_row_checks"]
                if not isinstance(fa4_checks, list):
                    raise typer.BadParameter("`fa4_row_checks` must be a list")
            if m_data.get("sealkv_merge_checks") is not None:
                sealkv_checks = m_data["sealkv_merge_checks"]

        try:
            bundle = build_triton_evolution_audit_bundle(
                incumbent_triton_source=incumbent_source.read_text(encoding="utf-8"),
                candidate_triton_source=candidate_source.read_text(encoding="utf-8"),
                compiled_ptx_path=ptx_path,
                kernel_name=kernel_name,
                output_dtype=output_dtype,
                samples=samples,
                observed_max_abs_drift=obs_drift,
                magnitude_sum=mag_sum,
                adam_checks=adam_checks,
                fa4_row_checks=fa4_checks,
                sealkv_merge_checks=sealkv_checks,
                trusted_allowed_output_params=allowed_output_param,
                trusted_output_arg_names=trusted_output_arg,
                require_compiled_ptx=(not allow_missing_ptx),
                fail_closed_unmodeled=fail_closed_unmodeled,
                require_explicit_fp_rounding=require_explicit_fp_rounding,
                max_reduction_depth=max_reduction_depth,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

        console.print_json(bundle.model_dump_json())
        if not bundle.passed:
            raise typer.Exit(code=1)

        if output_gate_json is not None:
            output_gate_json.parent.mkdir(parents=True, exist_ok=True)
            output_gate_json.write_text(
                json.dumps(bundle.gate_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    @app.command("xengine-meta-eval")
    def xengine_meta_eval_cmd(
        trials_path: Path = typer.Option(
            ...,
            "--trials",
            exists=True,
            dir_okay=False,
            help="JSON list or JSONL file of MetaEvalTrialReceipt entries.",
        ),
        include_seen: bool = typer.Option(
            False,
            "--include-seen",
            help="Include trials where unseen_task=false.",
        ),
        allow_manual: bool = typer.Option(
            False,
            "--allow-manual",
            help="Do not reject trials with manual_interventions > 0.",
        ),
        min_d_vs_a_gain: float = typer.Option(
            0.005,
            "--min-d-vs-a-gain",
            help="Minimum paired D_full_adaptive - A_bare mean gain required.",
        ),
        output: Path | None = typer.Option(None, "--output", "-o"),
    ) -> None:
        """Evaluate equal-budget A/B/C/D harness ablation receipts."""
        import json

        from evolith.xengine.meta_eval import MetaEvalTrialReceipt, evaluate_harness_ablation

        raw_text = trials_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            raise typer.BadParameter(f"Empty trials file: {trials_path}")
        try:
            if raw_text.startswith("["):
                raw_items = json.loads(raw_text)
            else:
                raw_items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
            receipts = [MetaEvalTrialReceipt.model_validate(item) for item in raw_items]
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid MetaEvalTrialReceipt payload: {exc}") from exc

        report = evaluate_harness_ablation(
            receipts,
            unseen_only=not include_seen,
            require_zero_manual=not allow_manual,
            min_d_vs_a_gain=min_d_vs_a_gain,
        )
        rendered = report.model_dump_json(indent=2)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
        console.print_json(rendered)
        if report.verdict in {"INVALID_COMPARISON", "REGRESSION"}:
            raise typer.Exit(code=1)

    @app.command("xengine-verify-routing-fixture")
    def xengine_verify_routing_fixture_cmd(
        fixture: Path = typer.Option(
            Path("docs/benchmarks/sm120_dsv41_routing_fixture_v1.json"),
            "--fixture",
            exists=True,
            dir_okay=False,
            help="Path to an empirical MoERoutingFixture JSON file.",
        ),
        expected_sha256: str = typer.Option(
            "",
            "--expected-sha256",
            help="Optional pinned SHA-256 digest (defaults to pinned DSV4.1 digest when matching default path).",
        ),
        num_tokens: int = typer.Option(
            32,
            "--num-tokens",
            min=1,
            help="Batch token count for uniform-vs-real expert overactivation audit.",
        ),
        trials: int = typer.Option(
            8,
            "--trials",
            min=1,
            help="Monte Carlo sampling trials per layer.",
        ),
    ) -> None:
        """Verify a SHA-256 pinned real-weight MoE routing fixture and report skew metrics."""
        import json

        from evolith.xengine.routing_fixtures import (
            PINNED_DSV41_ROUTING_FIXTURE_RELPATH,
            PINNED_DSV41_ROUTING_FIXTURE_SHA256,
            compute_routing_skew_metrics,
            fixture_sha256,
            load_and_verify_routing_fixture,
            measure_uniform_overactivation_ratio,
        )

        pin_sha: str | None = expected_sha256.strip() or None
        if pin_sha is None and fixture.as_posix().endswith(PINNED_DSV41_ROUTING_FIXTURE_RELPATH):
            pin_sha = PINNED_DSV41_ROUTING_FIXTURE_SHA256
        try:
            loaded = load_and_verify_routing_fixture(fixture, expected_sha256=pin_sha)
        except (FileNotFoundError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

        layer_reports = [
            {
                "layer_idx": layer.layer_idx,
                "skew": compute_routing_skew_metrics(layer.expert_probabilities),
                "overactivation": measure_uniform_overactivation_ratio(
                    layer, num_tokens, trials=trials
                ),
            }
            for layer in loaded.layers
        ]
        summary = {
            "fixture": fixture.as_posix(),
            "sha256": fixture_sha256(fixture),
            "model_family": loaded.model_family,
            "hardware": loaded.hardware,
            "num_experts": loaded.num_experts,
            "top_k": loaded.top_k,
            "layers": layer_reports,
        }
        console.print_json(json.dumps(summary))

    @app.command("xengine-build-candidate-layer")
    def xengine_build_candidate_layer_cmd(
        frozen_source: Path = typer.Option(
            ...,
            "--frozen-source",
            exists=True,
            dir_okay=False,
            help="Tar.gz produced by XEngineWorkspace.freeze_source.",
        ),
        output_layer: Path = typer.Option(..., "--output-layer", help="Output uncompressed OCI layer tar."),
        manifest_out: Path = typer.Option(..., "--manifest-out", help="Output LayerManifest JSON path."),
        base_manifest_sha256: str = typer.Option(..., "--base-manifest-sha256"),
        config_sha256: str = typer.Option(..., "--config-sha256"),
    ) -> None:
        """Build a reproducible offline Python worker + EvoKernels OCI layer tar and manifest."""
        from evolith.xengine.candidate_layer import build_layer

        try:
            manifest = build_layer(
                frozen_source,
                output_layer,
                base_manifest_sha256=base_manifest_sha256,
                config_sha256=config_sha256,
            )
        except (FileExistsError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        rendered = manifest.model_dump_json(indent=2)
        with manifest_out.open("x", encoding="utf-8") as stream:
            stream.write(rendered + "\n")
        console.print_json(rendered)

    @app.command("xengine-verify-candidate-layer")
    def xengine_verify_candidate_layer_cmd(
        manifest_path: Path = typer.Option(..., "--manifest", exists=True, dir_okay=False),
        layer_path: Path = typer.Option(..., "--layer", exists=True, dir_okay=False),
        snapshot_dir: Path | None = typer.Option(
            None, "--snapshot-dir", exists=True, file_okay=False
        ),
        observations_json: Path | None = typer.Option(
            None, "--observations-json", exists=True, dir_okay=False
        ),
        world_size: int = typer.Option(1, "--world-size", min=1),
        required_path: list[str] = typer.Option([], "--required-path"),
    ) -> None:
        """Verify an installed worker snapshot and/or multi-rank coverage against a LayerManifest."""
        import json

        from evolith.xengine.candidate_layer import (
            LayerManifest,
            RankObservation,
            require_rank_coverage,
            verify_installed_worker,
        )

        if snapshot_dir is None and observations_json is None:
            raise typer.BadParameter(
                "Provide at least one of `--snapshot-dir` or `--observations-json`."
            )
        try:
            manifest = LayerManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
            if snapshot_dir is not None:
                verify_installed_worker(manifest, layer_path, snapshot_dir)
            if observations_json is not None:
                raw_obs = json.loads(observations_json.read_text(encoding="utf-8"))
                if not isinstance(raw_obs, list):
                    raise ValueError("`--observations-json` must be a JSON list of RankObservation")
                obs = tuple(RankObservation.model_validate(item) for item in raw_obs)
                require_rank_coverage(
                    manifest,
                    obs,
                    layer=layer_path,
                    world_size=world_size,
                    required_paths=frozenset(required_path),
                )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

        console.print_json(
            json.dumps(
                {
                    "verified": True,
                    "manifest_fingerprint": manifest.fingerprint(),
                    "snapshot_checked": snapshot_dir is not None,
                    "rank_coverage_checked": observations_json is not None,
                }
            )
        )

    @app.command("xengine-scoped-ledger")
    def xengine_scoped_ledger_cmd(
        ledger_path: Path = typer.Option(
            Path(".evolith/xengine-rsi/scoped_experience_ledger.jsonl"),
            "--ledger",
            help="Path to scoped_experience_ledger.jsonl.",
        ),
        engine: str = typer.Option("xengine", "--engine"),
        model: str = typer.Option("DeepSeek-V4.1-Flash", "--model"),
        hardware: str = typer.Option("sm120", "--hardware"),
        tp_size: int = typer.Option(8, "--tp-size", min=1),
        limit: int = typer.Option(12, "--limit", min=1),
        transferable: bool = typer.Option(
            False,
            "--transferable",
            help="Also list opt-in hardware-agnostic transferable mechanisms from other scopes.",
        ),
    ) -> None:
        """Inspect the strictly partitioned (engine, model, hardware, tp_size) experience ledger."""
        import json

        from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger

        ledger = ScopedExperienceLedger(ledger_path)
        scope = ExperienceScopeKey(
            engine=engine,
            model=model,
            hardware=hardware,
            tp_size=tp_size,
        )
        entries = [e.model_dump(mode="json") for e in ledger.query(scope, limit=limit)]
        payload: dict[str, object] = {
            "scope": scope.canonical_key(),
            "scope_counts": ledger.scope_counts(),
            "entries": entries,
        }
        if transferable:
            payload["transferable_mechanisms"] = [
                e.model_dump(mode="json")
                for e in ledger.query_transferable_mechanisms(exclude_scope=scope, limit=limit)
            ]
        console.print_json(json.dumps(payload))


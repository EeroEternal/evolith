"""CLI commands integrating Evolith with Evalith Receipt v1 & Trajectory v1 protocols."""

from __future__ import annotations

import uuid
from pathlib import Path

import typer
from rich.console import Console

from evolith.core.evalith_receipt import (
    EvalithRegressionPolicy,
    EvalithVerdictStatus,
    load_evalith_receipt,
    run_evalith_subprocess,
)
from evolith.core.trajectory import (
    export_dpo_dataset,
    export_grpo_dataset,
    export_sft_dataset,
    load_trajectories,
    summarize_recent_failures_for_harness,
)
from evolith.models import EvolutionPlane
from evolith.zstep.archive import ZStepArchive
from evolith.zstep.evalith_bridge import ingest_evalith_receipt_into_archive


def _read_optional_text(path: Path | None) -> str:
    if path is None:
        return ""
    return path.read_text(encoding="utf-8")


def register_evalith(app: typer.Typer, console: Console) -> None:
    @app.command("evalith-ingest")
    def evalith_ingest_cmd(
        candidate_receipt: Path = typer.Argument(
            ..., help="Path to candidate `evalith.receipt.v1` JSON."
        ),
        archive_db: Path = typer.Option(
            Path("memory/zstep_archive.sqlite"),
            "--archive-db",
            help="Evolith ZStepArchive SQLite DB path.",
        ),
        evidence_root: Path = typer.Option(
            Path("memory/evalith_evidence"),
            "--evidence-root",
            help="Directory where ingested receipts, verdicts, trajectories, and patches are stored.",
        ),
        incumbent_receipt: Path | None = typer.Option(
            None, "--incumbent", help="Optional incumbent `evalith.receipt.v1` JSON."
        ),
        competitor_receipt: Path | None = typer.Option(
            None, "--competitor", help="Optional competitor `evalith.receipt.v1` JSON."
        ),
        patch_file: Path | None = typer.Option(
            None, "--patch", help="Optional unified diff patch associated with the candidate."
        ),
        bottleneck_file: Path | None = typer.Option(
            None,
            "--bottleneck-file",
            help="Optional `evalith analyze` Markdown/JSON summary captured before proposing the patch.",
        ),
        reasoning_file: Path | None = typer.Option(
            None,
            "--reasoning-file",
            help="Optional text/Markdown diagnosis chain recorded in TrajectoryV1.action.",
        ),
        parent_candidate_id: str | None = typer.Option(
            None,
            "--parent-candidate-id",
            help="Repair link pointing to a prior rejected candidate_id.",
        ),
        repair_of_failure: str = typer.Option("", "--repair-of-failure"),
        candidate_id: str | None = typer.Option(None, "--candidate-id"),
        hypothesis: str = typer.Option("", "--hypothesis"),
        upstream_sha: str = typer.Option("", "--upstream-sha"),
        plane: EvolutionPlane = typer.Option(EvolutionPlane.L1_KERNEL, "--plane"),
        max_tps_regression: float = typer.Option(3.0, "--max-tps-regression"),
        max_itl_p99_regression: float = typer.Option(25.0, "--max-itl-p99-regression"),
        min_tps_gain: float = typer.Option(1.0, "--min-tps-gain"),
        auto_sync_engines: bool | None = typer.Option(
            None, "--auto-sync-engines/--no-auto-sync-engines"
        ),
        zstep_repo: Path | None = typer.Option(None, "--zstep-repo"),
        xengine_repo: Path | None = typer.Option(None, "--xengine-repo"),
        sync_gdrive: bool = typer.Option(
            False,
            "--sync-gdrive",
            help="Idempotently archive evidence dir + trajectory.v1.json + trajectories.jsonl to Google Drive.",
        ),
        gdrive_folder_id: str | None = typer.Option(
            None,
            "--gdrive-folder-id",
            envvar="EVOLITH_GDRIVE_FOLDER_ID",
            help="Google Drive root folder ID for trajectory archive sync.",
        ),
    ) -> None:
        """Adjudicate Receipt v1, bind Trajectory v1, archive lineage, and optionally sync Drive."""
        cand = load_evalith_receipt(candidate_receipt)
        inc = load_evalith_receipt(incumbent_receipt) if incumbent_receipt is not None else None
        comp = load_evalith_receipt(competitor_receipt) if competitor_receipt is not None else None
        patch_bytes = patch_file.read_bytes() if patch_file is not None else b""
        policy = EvalithRegressionPolicy(
            max_tps_regression_pct=max_tps_regression,
            max_itl_p99_regression_pct=max_itl_p99_regression,
            min_weighted_tps_gain_pct=min_tps_gain,
        )

        archive_db.parent.mkdir(parents=True, exist_ok=True)
        with ZStepArchive(archive_db) as archive:
            res = ingest_evalith_receipt_into_archive(
                archive,
                cand,
                evidence_root=evidence_root,
                incumbent=inc,
                competitor=comp,
                policy=policy,
                candidate_id=candidate_id,
                patch_bytes=patch_bytes,
                hypothesis=hypothesis,
                reasoning_trace=_read_optional_text(reasoning_file),
                bottleneck_summary=_read_optional_text(bottleneck_file),
                parent_candidate_id=parent_candidate_id,
                repair_of_failure=repair_of_failure,
                upstream_sha=upstream_sha,
                plane=plane,
                auto_sync_engines=auto_sync_engines,
                zstep_repo=zstep_repo,
                xengine_repo=xengine_repo,
                sync_gdrive=sync_gdrive,
                gdrive_folder_id=gdrive_folder_id,
            )

        console.print_json(res.model_dump_json())
        if res.verdict.status != EvalithVerdictStatus.ACCEPTED:
            raise typer.Exit(code=1)

    @app.command("evalith-run")
    def evalith_run_cmd(
        endpoint: str = typer.Option(..., "--endpoint", help="Live OpenAI-compatible base URL."),
        model: str = typer.Option(..., "--model", help="Served model name."),
        suite: str = typer.Option("qwen4_plan1_plan2", "--suite"),
        engine: str = typer.Option("zstep", "--engine"),
        version: str = typer.Option("candidate", "--version"),
        hardware: str = typer.Option("unknown", "--hardware"),
        tp_size: int = typer.Option(1, "--tp-size", min=1),
        archive_db: Path = typer.Option(Path("memory/zstep_archive.sqlite"), "--archive-db"),
        evidence_root: Path = typer.Option(Path("memory/evalith_evidence"), "--evidence-root"),
        incumbent_receipt: Path | None = typer.Option(None, "--incumbent"),
        competitor_receipt: Path | None = typer.Option(None, "--competitor"),
        patch_file: Path | None = typer.Option(None, "--patch"),
        bottleneck_file: Path | None = typer.Option(None, "--bottleneck-file"),
        reasoning_file: Path | None = typer.Option(None, "--reasoning-file"),
        parent_candidate_id: str | None = typer.Option(None, "--parent-candidate-id"),
        hypothesis: str = typer.Option("", "--hypothesis"),
        evalith_bin: str = typer.Option("evalith", "--evalith-bin"),
        auto_sync_engines: bool | None = typer.Option(
            None, "--auto-sync-engines/--no-auto-sync-engines"
        ),
        zstep_repo: Path | None = typer.Option(None, "--zstep-repo"),
        xengine_repo: Path | None = typer.Option(None, "--xengine-repo"),
        sync_gdrive: bool = typer.Option(False, "--sync-gdrive"),
        gdrive_folder_id: str | None = typer.Option(
            None, "--gdrive-folder-id", envvar="EVOLITH_GDRIVE_FOLDER_ID"
        ),
    ) -> None:
        """Invoke external `evalith run`, bind Trajectory v1, and optionally sync Drive."""
        run_tag = uuid.uuid4().hex[:10]
        evidence_root.mkdir(parents=True, exist_ok=True)
        receipt_out = evidence_root / f"raw_{run_tag}.evalith.receipt.v1.json"

        cli_args = [
            "run",
            "--endpoint",
            endpoint,
            "--model",
            model,
            "--suite",
            suite,
            "--engine",
            engine,
            "--version",
            version,
            "--hardware",
            hardware,
            "--tp-size",
            str(tp_size),
            "--save-receipt",
            str(receipt_out),
        ]
        rc, output, receipt = run_evalith_subprocess(
            cli_args,
            receipt_out=receipt_out,
            evalith_bin=evalith_bin,
        )
        if receipt is None:
            console.print(f"[red]Evalith exited ({rc}) without writing a Receipt v1:[/red]\n{output}")
            raise typer.Exit(code=max(1, rc))

        inc = load_evalith_receipt(incumbent_receipt) if incumbent_receipt is not None else None
        comp = load_evalith_receipt(competitor_receipt) if competitor_receipt is not None else None
        patch_bytes = patch_file.read_bytes() if patch_file is not None else b""
        archive_db.parent.mkdir(parents=True, exist_ok=True)
        with ZStepArchive(archive_db) as archive:
            res = ingest_evalith_receipt_into_archive(
                archive,
                receipt,
                evidence_root=evidence_root,
                incumbent=inc,
                competitor=comp,
                patch_bytes=patch_bytes,
                hypothesis=hypothesis,
                reasoning_trace=_read_optional_text(reasoning_file),
                bottleneck_summary=_read_optional_text(bottleneck_file),
                parent_candidate_id=parent_candidate_id,
                auto_sync_engines=auto_sync_engines,
                zstep_repo=zstep_repo,
                xengine_repo=xengine_repo,
                sync_gdrive=sync_gdrive,
                gdrive_folder_id=gdrive_folder_id,
            )

        console.print_json(res.model_dump_json())
        if res.verdict.status != EvalithVerdictStatus.ACCEPTED:
            raise typer.Exit(code=1)

    @app.command("evalith-export-trajectories")
    def evalith_export_trajectories_cmd(
        source: Path = typer.Argument(
            ..., help="Path to `trajectories.jsonl` or evidence directory of `trajectory.v1.json` files."
        ),
        fmt: str = typer.Option(
            "sft",
            "--format",
            help="Export format: sft | dpo | grpo | harness-memory.",
        ),
        out: Path | None = typer.Option(
            None,
            "--out",
            help="Output path (.jsonl for sft/dpo/grpo, optional .md for harness-memory).",
        ),
        hardware: str | None = typer.Option(None, "--hardware"),
        tp_size: int | None = typer.Option(None, "--tp-size"),
        limit: int = typer.Option(5, "--limit", min=1),
    ) -> None:
        """Export `(State, Action, Receipt, Parent)` trajectories to SFT/DPO/GRPO or Harness memory."""
        records = load_trajectories(source)
        mode = fmt.strip().lower()
        if mode == "harness-memory":
            md = summarize_recent_failures_for_harness(
                records, hardware=hardware, tp_size=tp_size, limit=limit
            )
            console.print(md)
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(md, encoding="utf-8")
            return

        if out is None:
            console.print("[red]--out is required for sft, dpo, and grpo exports.[/red]")
            raise typer.Exit(code=2)

        if mode == "sft":
            n = export_sft_dataset(records, out)
        elif mode == "dpo":
            n = export_dpo_dataset(records, out)
        elif mode == "grpo":
            n = export_grpo_dataset(records, out)
        else:
            console.print(f"[red]Unsupported --format {fmt!r}. Use sft|dpo|grpo|harness-memory.[/red]")
            raise typer.Exit(code=2)
        console.print(
            f"[green]Exported {n} {mode.upper()} example(s) from {len(records)} trajectory record(s) -> {out}[/green]"
        )

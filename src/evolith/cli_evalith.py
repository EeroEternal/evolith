"""CLI commands integrating Evolith with external Evalith Receipt v1 judgments."""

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
from evolith.models import EvolutionPlane
from evolith.zstep.archive import ZStepArchive
from evolith.zstep.evalith_bridge import ingest_evalith_receipt_into_archive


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
            help="Directory where ingested receipts, verdicts, and dual-engine patches are stored.",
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
        candidate_id: str | None = typer.Option(None, "--candidate-id"),
        hypothesis: str = typer.Option("", "--hypothesis"),
        upstream_sha: str = typer.Option("", "--upstream-sha"),
        plane: EvolutionPlane = typer.Option(EvolutionPlane.L1_KERNEL, "--plane"),
        max_tps_regression: float = typer.Option(3.0, "--max-tps-regression"),
        min_tps_gain: float = typer.Option(1.0, "--min-tps-gain"),
        auto_sync_engines: bool | None = typer.Option(
            None, "--auto-sync-engines/--no-auto-sync-engines"
        ),
        zstep_repo: Path | None = typer.Option(None, "--zstep-repo"),
        xengine_repo: Path | None = typer.Option(None, "--xengine-repo"),
    ) -> None:
        """Adjudicate an Evalith Receipt v1 and ingest it into Evolith's lineage archive."""
        cand = load_evalith_receipt(candidate_receipt)
        inc = load_evalith_receipt(incumbent_receipt) if incumbent_receipt is not None else None
        comp = load_evalith_receipt(competitor_receipt) if competitor_receipt is not None else None
        patch_bytes = patch_file.read_bytes() if patch_file is not None else b""
        policy = EvalithRegressionPolicy(
            max_tps_regression_pct=max_tps_regression,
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
                upstream_sha=upstream_sha,
                plane=plane,
                auto_sync_engines=auto_sync_engines,
                zstep_repo=zstep_repo,
                xengine_repo=xengine_repo,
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
        hypothesis: str = typer.Option("", "--hypothesis"),
        evalith_bin: str = typer.Option("evalith", "--evalith-bin"),
        auto_sync_engines: bool | None = typer.Option(
            None, "--auto-sync-engines/--no-auto-sync-engines"
        ),
        zstep_repo: Path | None = typer.Option(None, "--zstep-repo"),
        xengine_repo: Path | None = typer.Option(None, "--xengine-repo"),
    ) -> None:
        """Invoke external `evalith run` and immediately ingest its Receipt v1 into Evolith."""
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
                auto_sync_engines=auto_sync_engines,
                zstep_repo=zstep_repo,
                xengine_repo=xengine_repo,
            )

        console.print_json(res.model_dump_json())
        if res.verdict.status != EvalithVerdictStatus.ACCEPTED:
            raise typer.Exit(code=1)

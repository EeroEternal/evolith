"""CLI commands for knowledge pack verification, read-only priors rebuild, and trusted baseline export."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from evolith.core.knowledge_packs import (
    EXPERIMENTS_DIRNAME,
    RUNS_REGISTRY_FILENAME,
    discover_knowledge_pack_dirs,
    rebuild_benchmark_priors,
    verify_repository_knowledge_packs,
)
from evolith.core.knowledge_tiering import (
    DEFAULT_HOT_PACK_BUDGET_BYTES,
    DEFAULT_HOT_RAW_RECEIPT_LIMIT,
    audit_knowledge_pack_tiering,
)
from evolith.core.promotion_ledger import (
    TRUSTED_BASELINE_BUNDLE_FILENAME,
    append_candidate_adjudication_to_pack,
    export_trusted_baseline_bundle,
)
from evolith.core.upstream_knowledge import (
    load_upstream_research_entries,
    verify_upstream_research_packs,
)


def register_knowledge(app: typer.Typer, console: Console) -> None:
    knowledge_app = typer.Typer(
        name="knowledge",
        help="Verify knowledge packs, rebuild read-only benchmark priors, and export trusted baselines.",
        add_completion=False,
    )

    @knowledge_app.command("rebuild")
    def rebuild_cmd(
        pack: str | None = typer.Option(
            None,
            "--pack",
            help="Optional pack directory name (e.g. `ascend_950pr`). Defaults to all registry-backed packs.",
        ),
        check: bool = typer.Option(
            False,
            "--check",
            help="Verify `benchmark_priors.json` matches raw receipts + promotion ledger without modifying files.",
        ),
        rebuild_ledger: bool = typer.Option(
            False,
            "--rebuild-ledger",
            "--sync-ledger",
            help="Append-only sync `ledger/promotions.jsonl` and `verdicts/*.verdict.json` from raw receipts before rebuilding priors.",
        ),
        bootstrap_from_scratch: bool = typer.Option(
            False,
            "--bootstrap-from-scratch",
            help="Re-bootstrap `ledger/promotions.jsonl` from scratch (for uninitialized packs only).",
        ),
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Repository root containing `knowledge_packs/`.",
        ),
    ) -> None:
        root = project_root.resolve()
        pack_dirs = discover_knowledge_pack_dirs(root)
        targets: list[Path] = []
        for pdir in pack_dirs:
            if pack is not None and pdir.name != pack:
                continue
            if (pdir / EXPERIMENTS_DIRNAME / RUNS_REGISTRY_FILENAME).is_file():
                targets.append(pdir)
            elif pack is not None:
                targets.append(pdir)

        if not targets:
            console.print(f"[red]No registry-backed knowledge packs found under {root / 'knowledge_packs'}[/red]")
            raise typer.Exit(code=1)

        all_violations: list[str] = []
        for pdir in targets:
            priors, errs = rebuild_benchmark_priors(
                pdir,
                check=check,
                rebuild_ledger=rebuild_ledger or bootstrap_from_scratch,
                bootstrap_from_scratch=bootstrap_from_scratch,
            )
            if errs:
                all_violations.extend(errs)
            else:
                mode = "CHECK OK" if check else "REBUILT"
                inc = priors.incumbent_run() if priors is not None else None
                inc_desc = f"{inc.run_key} ({inc.approval_state.value})" if inc is not None else "none"
                console.print(
                    f"[green][{mode}][/green] {pdir.name}: "
                    f"{len(priors.runs) if priors is not None else 0} runs, active baseline={inc_desc}"
                )

        if all_violations:
            for msg in all_violations:
                console.print(f"[red]{msg}[/red]")
            raise typer.Exit(code=1)

    @knowledge_app.command("promote-trial")
    def promote_trial_cmd(
        pack: str = typer.Option(
            "ascend_950pr",
            "--pack",
            help="Knowledge pack directory name under `knowledge_packs/`.",
        ),
        candidate_run_key: str = typer.Option(..., "--run-key", help="Candidate `run_key` in `runs_registry.json`."),
        candidate_run_id: str = typer.Option(..., "--run-id", help="Candidate `run_id` in `runs_registry.json`."),
        candidate_receipt_sha256: str = typer.Option(
            ..., "--receipt-sha256", help="Pinned 64-hex SHA-256 of `receipts/<run_id>.json`."
        ),
        evaluated_against: str = typer.Option(
            ...,
            "--evaluated-against",
            help="Incumbent `run_id` the candidate was evaluated against (triggers RETEST_REQUIRED if stale).",
        ),
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Repository root containing `knowledge_packs/`.",
        ),
    ) -> None:
        pack_dir = project_root.resolve() / "knowledge_packs" / pack
        try:
            _, ev = append_candidate_adjudication_to_pack(
                pack_dir,
                candidate_run_key=candidate_run_key,
                candidate_run_id=candidate_run_id,
                candidate_receipt_sha256=candidate_receipt_sha256,
                evaluated_against_incumbent_run_id=evaluated_against,
            )
        except Exception as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc

        _, errs = rebuild_benchmark_priors(pack_dir, check=False)
        if errs:
            for msg in errs:
                console.print(f"[red]{msg}[/red]")
            raise typer.Exit(code=1)
        console.print(
            f"[green][OK][/green] Appended seq={ev.sequence} for `{candidate_run_key}`: "
            f"verdict={ev.verdict}, state={ev.approval_state.value}"
        )

    @knowledge_app.command("verify")
    def verify_cmd(
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Repository root containing `knowledge_packs/`.",
        ),
        baseline_path: Path | None = typer.Option(
            None,
            "--baseline-path",
            help="Optional path to `.evolith_trusted_baseline.json` bundle.",
        ),
        require_trusted_baseline: bool = typer.Option(
            False,
            "--require-trusted-baseline",
            help="Fail if neither local `.git` nor a valid trusted baseline bundle is available.",
        ),
        verify_receipts: bool = typer.Option(
            True,
            "--verify-receipts/--no-verify-receipts",
            help="Verify SHA-256 and raw receipt parity for every archived run.",
        ),
        verify_ledger: bool = typer.Option(
            True,
            "--verify-promotion-ledger/--no-verify-promotion-ledger",
            help="Verify hash-chained promotion ledger and read-only generated benchmark priors.",
        ),
    ) -> None:
        violations = verify_repository_knowledge_packs(
            project_root.resolve(),
            baseline_path=baseline_path,
            require_trusted_baseline=require_trusted_baseline,
            verify_receipts=verify_receipts,
            verify_ledger=verify_ledger,
        )
        if violations:
            for v in violations:
                console.print(f"[red]{v}[/red]")
            raise typer.Exit(code=1)
        console.print("[green][OK][/green] Repository knowledge packs, raw receipts, and promotion ledger verified.")

    @knowledge_app.command("export-baseline")
    def export_baseline_cmd(
        baseline_ref: str = typer.Option(
            "origin/main",
            "--baseline-ref",
            help="Git commit/ref to snapshot into the trusted baseline bundle.",
        ),
        output: Path = typer.Option(
            Path(TRUSTED_BASELINE_BUNDLE_FILENAME),
            "--output",
            help="Destination path for the trusted baseline JSON bundle.",
        ),
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Git repository root.",
        ),
    ) -> None:
        bundle = export_trusted_baseline_bundle(
            project_root.resolve(),
            baseline_ref=baseline_ref,
            output_path=output,
        )
        console.print(
            f"[green][OK][/green] Exported trusted baseline `{bundle.baseline_ref}@{bundle.commit_sha[:10]}` "
            f"({len(bundle.packs)} pack(s), sha={bundle.bundle_sha256[:12]}) -> {output}"
        )

    @knowledge_app.command("audit-tiering")
    def audit_tiering_cmd(
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Repository root containing `knowledge_packs/`.",
        ),
        max_hot_bytes: int = typer.Option(
            DEFAULT_HOT_PACK_BUDGET_BYTES,
            "--max-hot-bytes",
            min=1,
            help="Per-pack Git hot-tier byte budget.",
        ),
        max_hot_raw_receipts: int = typer.Option(
            DEFAULT_HOT_RAW_RECEIPT_LIMIT,
            "--max-hot-raw-receipts",
            min=1,
            help="Per-pack Git hot-tier raw receipt file limit.",
        ),
        enforce_budget: bool = typer.Option(
            False,
            "--enforce-budget",
            help="Exit non-zero when any pack exceeds the hot-tier byte or receipt budget.",
        ),
        cold_archive_root: Path | None = typer.Option(
            None,
            "--cold-archive-root",
            exists=True,
            file_okay=False,
            help="Optional read-only local/mounted cold archive mirror for verifying offloaded receipt bytes & SHA-256.",
        ),
    ) -> None:
        """Report hot/cold storage footprint and validate `cold_archive_manifest.json` per pack."""
        import json

        root = project_root.resolve()
        cold_root = cold_archive_root.resolve() if cold_archive_root is not None else None
        summaries = []
        violations: list[str] = []
        over_budget = False
        for pack_dir in discover_knowledge_pack_dirs(root):
            summary, errs = audit_knowledge_pack_tiering(
                pack_dir,
                max_hot_bytes=max_hot_bytes,
                max_hot_raw_receipts=max_hot_raw_receipts,
                cold_archive_root=cold_root,
            )
            summaries.append(summary.model_dump(mode="json"))
            violations.extend(errs)
            over_budget = over_budget or summary.exceeds_hot_budget
        payload = {
            "packs": summaries,
            "total_hot_bytes": sum(int(s["hot_bytes"]) for s in summaries),
            "total_cold_bytes": sum(int(s["cold_archived_bytes"]) for s in summaries),
            "violations": violations,
        }
        console.print_json(json.dumps(payload))
        if violations or (enforce_budget and over_budget):
            raise typer.Exit(code=1)

    @knowledge_app.command("upstream-list")
    def upstream_list_cmd(
        source: str | None = typer.Option(
            None, "--source", help="Filter upstream research packs by source (e.g. `vllm`)."
        ),
        version: str | None = typer.Option(
            None, "--version", help="Filter upstream research packs by version (e.g. `0.36.0`)."
        ),
        project_root: Path = typer.Option(
            Path("."),
            "--project-root",
            help="Repository root containing `knowledge_packs/upstream/`.",
        ),
    ) -> None:
        """List and validate structured upstream research knowledge entries."""
        import json

        root = project_root.resolve()
        violations = verify_upstream_research_packs(root)
        if violations:
            for msg in violations:
                console.print(f"[red]{msg}[/red]")
            raise typer.Exit(code=1)
        entries = load_upstream_research_entries(root, source=source, version=version)
        payload = [
            {
                "entry_id": e.entry_id,
                "source": e.source,
                "version": e.version,
                "title": e.title,
                "outcomes": len(e.project_outcomes),
            }
            for e in entries
        ]
        console.print_json(json.dumps(payload))

    app.add_typer(knowledge_app, name="knowledge")

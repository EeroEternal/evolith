"""XEngine CLI commands: knowledge ops."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape as markup_escape
from rich.panel import Panel
from rich.table import Table

from evolith.cli_xengine.common import build_xengine_task


def register_knowledge_ops_commands(app: typer.Typer, console: Console) -> None:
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
            task = build_xengine_task(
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

        task = build_xengine_task(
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

    @app.command("xengine-harness-roi")
    def xengine_harness_roi_cmd(
        state_dir: Path = typer.Option(
            Path(".evolith/xengine-rsi"),
            "--state-dir",
            help="XEngine state directory containing archive.sqlite3 and evidence/*/stage-costs.json.",
        ),
        high_cost_stage_share: float = typer.Option(
            0.25,
            "--high-cost-stage-share",
            min=0.05,
            max=1.0,
            help="Wall-time share threshold for flagging zero-promotion intermediate stages.",
        ),
        output: Path | None = typer.Option(None, "--output", "-o"),
    ) -> None:
        """Compute accepted speedup per GPU-hour, Tier-0 cold agreement, and stage pruning hints."""
        from evolith.xengine.archive import XEngineArchive
        from evolith.xengine.meta_eval import build_harness_roi_report

        db_path = state_dir / "archive.sqlite3"
        if not db_path.is_file():
            raise typer.BadParameter(f"Archive database not found: {db_path}")
        agreement_path = state_dir / "hot_screen_agreement.jsonl"
        with XEngineArchive(db_path) as archive:
            report = build_harness_roi_report(
                archive,
                hot_screen_agreement_path=agreement_path if agreement_path.is_file() else None,
                high_cost_stage_share=high_cost_stage_share,
            )
        rendered = report.model_dump_json(indent=2)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n", encoding="utf-8")
        console.print_json(rendered)

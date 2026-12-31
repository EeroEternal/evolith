"""XEngine CLI commands: verification."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape as markup_escape
from rich.table import Table


def register_verification_commands(app: typer.Typer, console: Console) -> None:
    @app.command("evokernels-check")
    def evokernels_check(
        repo: Path = typer.Argument(..., exists=True, file_okay=False),
        engine: Path = typer.Argument(..., exists=True, file_okay=False),
        identity: bool = typer.Option(False, "--identity", help="Include source and wheel identities."),
        backend: str = typer.Option(
            "sm120",
            "--backend",
            "-b",
            help="Backend to verify (`sm120`, `sm90`, `sm100`, `dcu`, `ascend`, `sail`, or `auto`).",
        ),
    ) -> None:
        """Verify EvoKernels source parity and print per-file SHA-256 digests."""
        from evolith.xengine.evokernels import baseline_identity, check_sources

        try:
            if identity:
                console.print_json(data=baseline_identity(repo, engine, backend=backend))
            else:
                console.print_json(data=check_sources(repo, engine, backend=backend))
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc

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
            raw_reasons = report.get("reasons", [])
            if isinstance(raw_reasons, list):
                for reason in raw_reasons:
                    console.print(markup_escape(f"  - {reason}"))
        if not report["passed"]:
            raise typer.Exit(code=1)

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

    @app.command("xengine-verify-decode-safety")
    def xengine_verify_decode_safety_cmd(
        suite_json: Path = typer.Option(
            ...,
            "--suite",
            exists=True,
            dir_okay=False,
            help="JSON DecodeSafetySuiteInput (HC Split-K workspace, warmup, KV ownership, aliasing, graph replay).",
        ),
    ) -> None:
        """Run deterministic fail-closed decode safety checks (Issue #216 P0)."""
        from evolith.xengine.decode_safety_verifier import verify_decode_safety_file

        report = verify_decode_safety_file(suite_json)
        console.print_json(report.model_dump_json(indent=2))
        if not report.passed:
            raise typer.Exit(code=1)

"""XEngine CLI commands: offline analysis."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console


def register_offline_analysis_commands(app: typer.Typer, console: Console) -> None:
    @app.command("xengine-read-telemetry")
    def read_telemetry(
        root: Path = typer.Option(..., exists=True, file_okay=False),
        model_uid: str = typer.Option(...),
        commit: str = typer.Option(...),
        replica: int = typer.Option(0, min=0),
        minutes: int = typer.Option(60, min=1, max=1440),
        as_of_ms: int | None = typer.Option(None, min=1),
        shadow_out: Path | None = typer.Option(None, dir_okay=False),
    ) -> None:
        """Inspect one replica and optionally export distinct shadow request shapes."""
        import json
        import time
        from dataclasses import asdict

        from evolith.xengine.production_telemetry import read_window

        try:
            report, rows = read_window(
                root, model_uid, replica, commit, as_of_ms or time.time_ns() // 1000000, minutes
            )
            if shadow_out is not None:
                if not rows:
                    raise ValueError("No usable request samples")
                with shadow_out.open("x", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(asdict(row.shadow())) + "\n")
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(
                "Invalid telemetry selection, snapshot or output file"
            ) from exc
        typer.echo(report.model_dump_json(indent=2))

    @app.command("xengine-replay-self-host-traffic")
    def replay_self_host_traffic(
        audit: Path = typer.Option(..., exists=True, dir_okay=False),
        out: Path = typer.Option(..., dir_okay=False),
    ) -> None:
        """Replay a sanitized primary-session audit without contacting the serving engine."""
        import json

        from evolith.xengine.self_host_traffic import replay_audit

        try:
            report = replay_audit(audit)
            with out.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
        except (KeyError, TypeError, ValueError, OSError) as exc:
            raise typer.BadParameter("Invalid session audit or unavailable output path") from exc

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
        import json
        from dataclasses import asdict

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
        import json
        from dataclasses import asdict
        from typing import Literal, cast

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

    @app.command("xengine-detect-cliffs")
    def xengine_detect_cliffs_cmd(
        sweep_json: Path = typer.Option(
            ...,
            "--sweep",
            exists=True,
            dir_okay=False,
            help="JSON CliffSweepInput describing adjacent-M latency observations.",
        ),
        output: Path | None = typer.Option(
            None,
            "--out",
            help="Optional fresh destination path to write the PerformanceCliffReport JSON.",
        ),
    ) -> None:
        """Detect adjacent-shape performance cliffs, missing buckets, and re-measurement targets."""
        from evolith.xengine.cliff_detector import detect_cliffs_from_file

        report = detect_cliffs_from_file(sweep_json)
        rendered = report.model_dump_json(indent=2)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                stream.write(rendered + "\n")
        console.print_json(rendered)

    @app.command("xengine-shape-dispatch")
    def xengine_shape_dispatch_cmd(
        bundle_json: Path = typer.Option(
            ...,
            "--bundle",
            exists=True,
            dir_okay=False,
            help="JSON ShapeDispatchBundleInput for reproducible offline replay and policy generation.",
        ),
        output: Path | None = typer.Option(
            None,
            "--out",
            help="Optional fresh destination path to write the replay + policy + shadow JSON.",
        ),
    ) -> None:
        """Reproducibly replay candidate rankings, synthesize shape dispatch policies, and score shadow decisions."""
        import json

        from evolith.xengine.shape_dispatch import run_shape_dispatch_bundle

        result = run_shape_dispatch_bundle(bundle_json)
        rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                stream.write(rendered + "\n")
        console.print_json(rendered)

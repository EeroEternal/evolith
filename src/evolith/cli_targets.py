from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import typer

from evolith.hardware import list_accelerators
from evolith.lab.contracts import refusal
from evolith.model_families import list_model_families
from evolith.targets import list_targets, load_profile
from evolith.targets.export_nebula import export_profile_for_nebula


def _emit(value: dict) -> None:
    typer.echo(json.dumps(value, indent=2, allow_nan=False))


def register_targets(app: typer.Typer) -> None:
    @app.command("profiles")
    def profiles_cmd(
        profiles_dir: Annotated[Path, typer.Option()] = Path("profiles"),
    ) -> None:
        """List registered hardware backends, model families, targets, and declarative profiles."""
        loaded_profiles = []
        if profiles_dir.is_dir():
            for path in sorted(profiles_dir.glob("*.json")):
                p = load_profile(path)
                loaded_profiles.append(
                    {
                        "name": p.name,
                        "path": str(path),
                        "engine": p.engine,
                        "hardware": p.hardware.name,
                        "model_family": p.model_family.name,
                        "docker_dockerfile": p.docker_dockerfile,
                        "approved_policy_path": p.approved_policy_path,
                    }
                )
        _emit(
            {
                "hardware": [asdict(h) for h in list_accelerators()],
                "model_families": [asdict(m) for m in list_model_families()],
                "targets": [asdict(t) for t in list_targets()],
                "profiles": loaded_profiles,
            }
        )

    @app.command("export-nebula")
    def export_nebula(
        profile: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
        image: Annotated[str, typer.Option(help="Target xengine Docker image tag for Nebula.")],
        model_uid: Annotated[str, typer.Option(help="Nebula model UID.")],
        model_dir: Annotated[str, typer.Option(help="Model path inside /model or host mount.")],
        output: Annotated[Path, typer.Option()] = Path("dist/nebula"),
        policy: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
        world_size: Annotated[int | None, typer.Option(min=1, max=8)] = None,
        replicas: Annotated[int, typer.Option(min=1, max=64)] = 1,
    ) -> None:
        """Export an approved Evolith profile and policy to a Nebula deployment bundle."""
        try:
            result = export_profile_for_nebula(
                profile,
                image=image,
                model_uid=model_uid,
                model_dir=model_dir,
                output_dir=output,
                policy_override_path=policy,
                world_size=world_size,
                replicas=replicas,
            )
            _emit(result)
        except (ImportError, KeyError, RuntimeError, ValueError, TypeError, OSError) as exc:
            _emit(refusal(str(exc)))
            raise typer.Exit(2) from exc

    @app.command("xengine-sail-evolve")
    def xengine_sail_evolve(
        remote: Annotated[str, typer.Option(help="SSH destination, e.g. user@gpu-server.")],
        local_xengine_repo: Annotated[Path, typer.Option(exists=True, file_okay=False)],
        remote_root: Annotated[Path, typer.Option()],
        model_dir: Annotated[Path, typer.Option()],
        output: Annotated[Path, typer.Option()] = Path("results"),
        port: Annotated[int, typer.Option(min=1, max=65535)] = 22,
        container_image: Annotated[str | None, typer.Option()] = None,
        control_path: Annotated[Path | None, typer.Option()] = None,
        initial_policy_path: Annotated[
            Path | None, typer.Option(exists=True, dir_okay=False)
        ] = None,
        parent_run: Annotated[str | None, typer.Option()] = None,
        prompt_ids: Annotated[str, typer.Option()] = "671,6102,294,8760,344",
        decode_tokens: Annotated[int, typer.Option()] = 32,
        bench_tier: Annotated[str, typer.Option()] = "evolve:8:16:256:64",
        observe_bench_tier: Annotated[str, typer.Option()] = "observe:4:4:256:16",
        max_model_len: Annotated[int | None, typer.Option(min=512, max=131072)] = None,
        max_pages_per_seq: Annotated[int | None, typer.Option(min=4, max=1024)] = None,
        max_step_tokens: Annotated[int | None, typer.Option(min=256, max=16384)] = None,
        max_prefill_chunk: Annotated[int | None, typer.Option(min=256, max=16384)] = None,
        cycles: Annotated[int, typer.Option(min=1, max=8)] = 2,
        evaluations: Annotated[int, typer.Option(min=1, max=64)] = 12,
        model_evaluations: Annotated[int, typer.Option(min=1, max=12)] = 3,
        families_per_cycle: Annotated[int, typer.Option(min=1, max=8)] = 2,
        rounds: Annotated[int, typer.Option(min=5, max=101)] = 11,
        iterations: Annotated[int, typer.Option(min=1, max=1000)] = 25,
        model_pairs: Annotated[int, typer.Option(min=5, max=19)] = 5,
        min_share: Annotated[float, typer.Option(min=0.001, max=0.99)] = 0.03,
        time_budget: Annotated[int, typer.Option(min=60, max=7200)] = 3600,
    ) -> None:
        """Observe 8x810E SAIL operator costs, confirm micro-winners, and verify against incumbent."""
        try:
            from evolith.targets.xengine.sail import (
                DEFAULT_SAIL_CONTAINER_IMAGE,
                XEngineSailEvolution,
                XEngineSailEvolutionConfig,
            )

            if decode_tokens not in (32, 64):
                raise typer.BadParameter("`--decode-tokens` must be 32 or 64")
            sail_decode_tokens: Literal[32, 64] = 32 if decode_tokens == 32 else 64
            result = XEngineSailEvolution(
                XEngineSailEvolutionConfig(
                    remote=remote,
                    port=port,
                    local_xengine_repo=local_xengine_repo,
                    remote_root=remote_root,
                    model_dir=model_dir,
                    output=output,
                    container_image=container_image or DEFAULT_SAIL_CONTAINER_IMAGE,
                    control_path=control_path,
                    initial_policy_path=initial_policy_path,
                    parent_run=parent_run,
                    prompt_ids=prompt_ids,
                    decode_tokens=sail_decode_tokens,
                    bench_tier=bench_tier,
                    observe_bench_tier=observe_bench_tier,
                    max_model_len=max_model_len,
                    max_pages_per_seq=max_pages_per_seq,
                    max_step_tokens=max_step_tokens,
                    max_prefill_chunk=max_prefill_chunk,
                    cycles=cycles,
                    evaluations=evaluations,
                    model_evaluations=model_evaluations,
                    families_per_cycle=families_per_cycle,
                    rounds=rounds,
                    iterations=iterations,
                    model_pairs=model_pairs,
                    min_share=min_share,
                    seconds=time_budget,
                )
            ).run()
            _emit(result)
        except (ImportError, RuntimeError, ValueError, TypeError, OSError) as exc:
            _emit(refusal(str(exc)))
            raise typer.Exit(2) from exc

"""XEngine CLI command package, partitioned by command domain."""

from __future__ import annotations

import typer
from rich.console import Console

from evolith.cli_xengine.evolution import register_evolution_commands
from evolith.cli_xengine.knowledge_ops import register_knowledge_ops_commands
from evolith.cli_xengine.offline_analysis import register_offline_analysis_commands
from evolith.cli_xengine.verification import register_verification_commands


def register_xengine(app: typer.Typer, console: Console) -> None:
    register_evolution_commands(app, console)
    register_verification_commands(app, console)
    register_knowledge_ops_commands(app, console)
    register_offline_analysis_commands(app, console)


__all__ = ["register_xengine"]

from __future__ import annotations

import typer
from rich.console import Console

from evolith.cli_demo import register_demo
from evolith.cli_evalith import register_evalith
from evolith.cli_knowledge import register_knowledge
from evolith.cli_ops import register_ops
from evolith.cli_research import app as research_app
from evolith.cli_targets import register_targets
from evolith.cli_workbench import register_workbench
from evolith.cli_xengine import register_xengine
from evolith.lab.cli import register

app = typer.Typer(
    name="evolith",
    help="Evolith: independently verified and measured GPU inference optimization.",
    add_completion=False,
)
console = Console()

register_demo(app, console)
register_evalith(app, console)
register_knowledge(app, console)
app.add_typer(research_app, name="research", help="Search research and run offline diagnostics.")
register_ops(app, console)
register_targets(app)
register_xengine(app, console)
register_workbench(app, console)
register(app)

if __name__ == "__main__":
    app()

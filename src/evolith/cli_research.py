"""Search public techniques, track upstream changes and inspect public evidence."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from pathlib import Path
from zipfile import BadZipFile

import typer

from evolith.xengine.research_catalog import read_tree, search, sync
from evolith.xengine.research_diagnostics import Diagnostics, counter_experiments

app = typer.Typer(no_args_is_help=True)
INDEX = Path(".evolith/research/catalog.sqlite3")


def emit(data: object) -> None:
    typer.echo(json.dumps(data, allow_nan=False, ensure_ascii=False))


@app.command("sync")
def update(
    tree: Path | None = typer.Option(None, exists=True, dir_okay=False),
    bundle: Path | None = typer.Option(None, exists=True, dir_okay=False),
    index: Path = INDEX,
    interval_seconds: int | None = typer.Option(None, min=300),
):
    """Import the LXE Git tree once or poll in the foreground. Never change reviewed cards."""
    if bundle and tree is None:
        raise typer.BadParameter("An offline bundle requires its matching --tree")
    if tree and interval_seconds:
        raise typer.BadParameter("Polling requires the live upstream")
    while True:
        try:
            emit(sync(index, read_tree(tree), bundle=bundle, fetch=tree is None))
        except (ValueError, KeyError, TypeError, OSError, BadZipFile) as error:
            if not interval_seconds:
                raise typer.BadParameter(str(error)) from error
            typer.echo(f"Upstream snapshot rejected: {error}", err=True)
        if not interval_seconds:
            return
        time.sleep(interval_seconds)


@app.command("search")
def lookup(query: str, index: Path = INDEX, limit: int = typer.Option(10, min=1, max=100)):
    """Search reviewed probes and the offline technique documents."""
    emit(search(index, query, limit))


@app.command("diagnose")
def diagnose(
    observations: Path,
    target_gain: float | None = typer.Option(None, min=0.0),
):
    """Evaluate paired A/A, aligned rank or speculative decoding observations offline."""
    try:
        data = Diagnostics.model_validate_json(observations.read_bytes())
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error
    result = data.analyze()
    if target_gain is not None:
        if not math.isfinite(target_gain) or target_gain <= 0:
            raise typer.BadParameter("Expected a positive fractional target gain.")
        result["counter_experiments"] = counter_experiments(result, target_gain)
    emit(result)


@app.command("schema")
def schema():
    """Print the input schema for offline diagnostics."""
    emit(Diagnostics.model_json_schema())


@app.command("history")
def history(
    scope: str,
    archive: Path = Path(".evolith/xengine-rsi/archive.sqlite3"),
    limit: int = typer.Option(32, min=1, max=100),
):
    """Read forecasts, observed public deltas and retry conditions for one scope."""
    from evolith.xengine.archive import read_research_history

    try:
        db = sqlite3.connect(archive.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            db.row_factory = sqlite3.Row
            emit(read_research_history(db, scope, limit))
        finally:
            db.close()
    except sqlite3.Error as error:
        raise typer.BadParameter(str(error)) from error

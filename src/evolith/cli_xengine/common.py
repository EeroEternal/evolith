"""Shared task-construction and Git-detection helpers for `cli_xengine`."""

from __future__ import annotations

from pathlib import Path

import typer


def build_xengine_task(
    *,
    source: str | None,
    host: str | None,
    user: str | None,
    model_dir: str | None,
    rustup_root: str | None,
    baseline_sha: str | None,
    propose_only: bool,
    extra_fields: dict[str, object],
):
    from evolith.xengine.task import XEngineRSITask

    values: dict[str, object] = {
        "project_root": Path.cwd(),
        "source_repo": Path(source or "../XEngine").expanduser().resolve(),
        "propose_only": propose_only,
    }
    if host is not None:
        values["remote_host"] = host
    if user is not None:
        values["remote_user"] = user
    if model_dir is not None:
        values["model_dir"] = model_dir
    if rustup_root is not None:
        values["remote_rustup_root"] = rustup_root
    if baseline_sha is not None:
        values["baseline_sha"] = baseline_sha
    for key, val in extra_fields.items():
        if val is not None:
            values[key] = val
    if values.get("agent_replay_contract") is not None:
        from evolith.xengine.replay_contract import ReplayContract

        path = Path(str(values["agent_replay_contract"]))
        values["agent_replay_contract"] = ReplayContract.model_validate_json(path.read_bytes())
    if values.get("fa4_execution") is not None:
        from evolith.xengine.task import Fa4ExecutionSpec

        try:
            values["fa4_execution"] = Fa4ExecutionSpec.model_validate_json(
                Path(str(values["fa4_execution"])).read_bytes()
            )
        except (OSError, ValueError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--fa4-execution") from exc
    task = XEngineRSITask.model_validate(values)
    if not propose_only and not task.remote_host.strip():
        raise typer.BadParameter(
            "Remote GPU host is required unless --propose-only is set; "
            "pass --host or set EVOLITH_XENGINE_HOST."
        )
    return task


def detect_local_upstream_sha() -> str:
    import subprocess

    upstream_dir = Path.cwd() / "targets/xengine/upstream"
    if not (upstream_dir / ".git").exists():
        return ""
    res = subprocess.run(
        ["git", "rev-parse", "--short=7", "HEAD"],
        cwd=upstream_dir,
        text=True,
        capture_output=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else ""

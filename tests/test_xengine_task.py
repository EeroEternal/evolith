from pathlib import Path

import pytest
from pydantic import ValidationError

from evolith.xengine.task import XEngineRSITask


def make_task(tmp_path: Path) -> XEngineRSITask:
    return XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "original-xengine",
        baseline_sha="596d4ef",
    )


def test_task_keeps_all_source_inside_evolith(tmp_path: Path) -> None:
    task = make_task(tmp_path)

    assert task.upstream_dir == tmp_path / "targets/xengine/upstream"
    assert task.candidates_dir == tmp_path / "targets/xengine/candidates"
    assert task.state_dir == tmp_path / ".evolith/xengine-rsi"
    assert task.baseline_cache_dir == tmp_path / ".evolith/xengine-rsi/baseline-cache"
    assert task.max_generations == 1
    # T0-1a: default screen_tiers covers both single-stream latency (c1) and batched concurrency (c32)
    screen_labels = {item.split(":", 1)[0] for item in task.screen_tiers.split(";")}
    assert screen_labels == {"in512_c1", "in512_c32"}
    assert task.premise_strike_limit == 2
    assert task.parity_prefill_chunk == 24
    assert task.repeats == 4
    assert task.min_paired_se_z == 2.0


def test_task_rejects_overlapping_public_and_hidden_tiers(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="disjoint"):
        XEngineRSITask(
            project_root=tmp_path,
            source_repo=tmp_path / "original-xengine",
            baseline_sha="596d4ef",
            screen_tiers="in512_c1:1:8:512:64",
            verify_tiers="in512_c1:1:8:512:256",
        )


def test_screen_cv_threshold_requires_screen_repeats(tmp_path: Path) -> None:
    # P4 fix: screen CV early-stop with the default screen_repeats=1 would be a
    # silent no-op (CV=0). The task validator must fail fast instead.
    with pytest.raises(ValidationError, match="screen_repeats >= 2"):
        XEngineRSITask(
            project_root=tmp_path,
            source_repo=tmp_path / "original-xengine",
            baseline_sha="596d4ef",
            screen_cv_threshold=0.10,
            screen_repeats=1,
        )

    # >= 2 repeats is accepted.
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "original-xengine",
        baseline_sha="596d4ef",
        screen_cv_threshold=0.10,
        screen_repeats=2,
    )
    assert task.screen_repeats == 2
    assert task.screen_cv_threshold == 0.10

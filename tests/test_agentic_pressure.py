from argparse import Namespace
from pathlib import Path

import pytest


def test_agentic_pressure_requires_evidence_for_each_phase(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_agentic_pressure import validate

    args = Namespace(agents=1, padding=8192, sync=True)
    before = dict(
        tool_pause_marked_total=0,
        tool_continuation_hit_total=0,
        agent_retention_sync_ok_total=0,
        agent_retention_sync_failed_total=0,
    )
    paused = dict(
        agent_retention_sync_ok_total=1,
        kv_retention_active_branches=1,
        kv_retention_tracked_blocks=64,
        prefix_cache_evictions_total=10,
    )
    pressure = dict(paused, prefix_cache_evictions_total=11)
    resumed = dict(
        pressure,
        agent_retention_sync_ok_total=2,
        tool_pause_marked_total=1,
        tool_continuation_hit_total=1,
    )
    end = dict(
        agent_retention_sync_ok_total=3,
        agent_retention_sync_failed_total=0,
        kv_retention_active_branches=0,
        kv_retention_tracked_blocks=0,
    )
    turns = [{"cold": {"prompt": 8192}, "warm": {"cached": 0}}]
    validate(args, before, paused, pressure, turns, resumed, end)
    with pytest.raises(RuntimeError, match="no eviction"):
        validate(args, before, paused, paused, turns, resumed, end)
    with pytest.raises(RuntimeError, match="low reuse"):
        validate(args, before, paused, None, turns, resumed, end)
    with pytest.raises(RuntimeError, match="incomplete retention stage"):
        validate(
            args,
            before,
            paused,
            pressure,
            turns,
            dict(resumed, agent_retention_sync_ok_total=1),
            end,
        )
    with pytest.raises(RuntimeError, match="release failed"):
        validate(
            args, before, paused, pressure, turns, resumed, dict(end, kv_retention_tracked_blocks=1)
        )


def test_kv_tier_requires_restore_during_resume(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_agentic_pressure import check_tier

    paused = dict(L2_BlockStored=3)
    pressure = dict(L2_BlockStored=10, L2_BlockRemoved=3, restored=384)
    after = dict(pressure, GPU_BlockStored=8, L2_BlockRemoved=5, restored=640)
    turns = [{"warm": {"prompt": 1024}}]
    check_tier("dram", paused, pressure, after, turns)
    with pytest.raises(RuntimeError, match="no DRAM restore"):
        check_tier("dram", paused, pressure, dict(after, restored=384), turns)
    with pytest.raises(RuntimeError, match="no DRAM restore"):
        check_tier("dram", paused, pressure, dict(after, L2_BlockRemoved=3), turns)
    with pytest.raises(RuntimeError, match="no offload"):
        check_tier("dram", pressure, pressure, after, turns)
    with pytest.raises(RuntimeError, match="unexpected L2"):
        check_tier("hbm", paused, pressure, after, turns)


def test_paired_workload_is_reproducible_and_branch_scoped(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from verify_agentic_pressure import token_source, workload

    first = workload("test", 16, token_source("one", "branch-1"))
    assert first == workload("test", 16, token_source("one", "branch-1"))
    assert first != workload("test", 16, token_source("one", "branch-2"))
    assert first != workload("test", 16, token_source("two", "branch-1"))


def test_comparator_rejects_other_inputs_and_unverified_receipts(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import compare_agentic_tiers as comparison

    receipt = tmp_path / "trial.log"
    receipt.write_text('{"trial":"trial","verified":false}\n')
    with pytest.raises(RuntimeError, match="verified paired"):
        comparison.load_run(receipt)

    def run(tier):
        config = Namespace(model="test", tier=tier, trial="one", agents=1, padding=128)
        return config, ["input", tier], {"prompt_tokens": [180], "resume_hashes": ["r"]}

    monkeypatch.setattr(comparison, "load_run", run)
    with pytest.raises(RuntimeError, match="mismatched workload"):
        comparison.compare("hbm", "dram")

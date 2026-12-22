from __future__ import annotations

from pathlib import Path

import pytest

from evolith.xengine.campaigns import (
    ArchivedNicheOutcome,
    WorkloadBottleneckObservation,
    apply_campaign_to_task,
    list_campaigns,
    resolve_campaign,
    select_campaign,
)
from evolith.xengine.task import XEngineRSITask


def test_campaigns_are_ordered_by_roi_priority_and_resolve_aliases() -> None:
    campaigns = list_campaigns()
    assert [c.priority_rank for c in campaigns] == [
        "T1-1",
        "T1-2",
        "T1-3",
        "T2-1",
        "T2-2",
        "T2-3",
        "T2-4",
        "T2-5",
        "T2-6",
        "T3-1",
        "T3-2",
    ]
    assert resolve_campaign("none") is None
    assert resolve_campaign("t1-1") == campaigns[0]
    assert resolve_campaign("device-decode") == campaigns[0]
    assert resolve_campaign("T1-2") == campaigns[1]
    assert resolve_campaign("chunked-prefill") == campaigns[2]
    assert resolve_campaign("spec-decode") == campaigns[5]
    assert resolve_campaign("agent-adaptive") == campaigns[6]
    assert resolve_campaign("qwen4-sm120") == campaigns[8]
    assert resolve_campaign("qwen4-6000d") == campaigns[8]

    with pytest.raises(ValueError, match="Unknown campaign"):
        resolve_campaign("t9-unknown")


def test_auto_campaign_fails_over_when_primary_niche_is_frozen() -> None:
    campaigns = list_campaigns()
    assert resolve_campaign("auto", blocked_niches={}) == campaigns[0]

    blocked_t1_1 = {campaigns[0].primary_niche_key: ["g0001-a", "g0002-b"]}
    assert resolve_campaign("auto", blocked_niches=blocked_t1_1) == campaigns[1]

    blocked_t1_1_and_2 = {
        **blocked_t1_1,
        campaigns[1].primary_niche_key: ["g0003-c", "g0004-d"],
    }
    assert resolve_campaign("auto", blocked_niches=blocked_t1_1_and_2) == campaigns[2]

    all_blocked = {c.primary_niche_key: ["strike-1", "strike-2"] for c in campaigns}
    assert resolve_campaign("auto", blocked_niches=all_blocked) is None


def test_apply_campaign_to_task_narrows_allowed_roots_and_complexity_budget(
    tmp_path: Path,
) -> None:
    base = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "xengine")
    spec = resolve_campaign("t1-1")
    assert spec is not None

    scoped = apply_campaign_to_task(base, spec)
    assert scoped.allowed_roots == spec.allowed_roots
    assert "worker/xengine_worker/kernels_sm120/shm_allreduce.py" in scoped.allowed_roots
    assert "worker/xengine_worker/kernels_sm120/norm_quant.py" not in scoped.allowed_roots
    assert scoped.complexity_free_lines == 180
    assert scoped.max_changed_lines == 320
    # Original task instance remains untouched
    assert base.complexity_free_lines == 120


def test_auto_campaign_ranks_by_measured_workload_and_archive_outcomes() -> None:
    obs = [
        WorkloadBottleneckObservation(
            bottleneck_key="spec_decode",
            measured_cost_share=0.62,
            evidence="baseline screen: spec_c8 mean_acceptance_length=3.1",
        ),
        WorkloadBottleneckObservation(
            bottleneck_key="chunked_prefill",
            measured_cost_share=0.25,
            evidence="baseline screen: p99_itl/tpot=3.2x",
        ),
    ]
    decision = select_campaign("auto", blocked_niches={}, observations=obs)
    assert decision.selected is not None
    assert decision.selected.campaign_id == "t2-3-spec-decode-graph"
    assert decision.capability_gap is None
    assert "spec_decode" in decision.rationale
    assert decision.ranked_candidates[0]["campaign_id"] == "t2-3-spec-decode-graph"

    # When two campaigns tie on workload share, positive archive outcomes win and repeated rejections lose
    tied_obs = [
        WorkloadBottleneckObservation("device_decode", 0.50, "decode trace"),
        WorkloadBottleneckObservation("dispatch_buckets", 0.50, "dispatch trace"),
    ]
    campaigns = list_campaigns()
    outcomes = {
        campaigns[0].primary_niche_key: ArchivedNicheOutcome(
            niche_key=campaigns[0].primary_niche_key,
            attempts=2,
            accepted=0,
            rejected=2,
            best_gain=0.0,
            mean_gain=-0.01,
        ),
        campaigns[1].primary_niche_key: ArchivedNicheOutcome(
            niche_key=campaigns[1].primary_niche_key,
            attempts=2,
            accepted=1,
            rejected=1,
            best_gain=0.06,
            mean_gain=0.03,
        ),
    }
    hist_decision = select_campaign(
        "auto",
        blocked_niches={},
        observations=tied_obs,
        archive_outcomes=outcomes,
    )
    assert hist_decision.selected is not None
    assert hist_decision.selected.campaign_id == "t1-2-dispatch-buckets"


def test_auto_campaign_reports_capability_gap_when_top_bottleneck_unsupported() -> None:
    # 1. Largest bottleneck unsupported, secondary bottleneck supported -> reports gap AND picks secondary
    mixed_obs = [
        WorkloadBottleneckObservation(
            bottleneck_key="moe_weight_bandwidth_nvfp4",
            measured_cost_share=0.72,
            evidence="step_03: 72% step latency in W4A16 MoE weights",
        ),
        WorkloadBottleneckObservation(
            bottleneck_key="chunked_prefill",
            measured_cost_share=0.28,
            evidence="baseline screen: mixed-step ITL spike",
        ),
    ]
    dec_mixed = select_campaign("auto", blocked_niches={}, observations=mixed_obs)
    assert dec_mixed.capability_gap is not None
    assert dec_mixed.capability_gap["bottleneck_key"] == "moe_weight_bandwidth_nvfp4"
    assert dec_mixed.selected is not None
    assert dec_mixed.selected.campaign_id in ("t1-3-chunked-prefill", "t2-4-agent-adaptive-kv-sched")
    assert "CAPABILITY_GAP" in dec_mixed.rationale

    # 2. Only unsupported bottleneck observed -> reports capability gap and returns selected=None
    unsupported_only = [
        WorkloadBottleneckObservation(
            bottleneck_key="nvfp4_w4a8_kernel_missing",
            measured_cost_share=0.90,
            evidence="FlashInfer 0.7.6 lacks SM120 w4a8_nvfp4",
        )
    ]
    dec_gap = select_campaign("auto", blocked_niches={}, observations=unsupported_only)
    assert dec_gap.selected is None
    assert dec_gap.capability_gap is not None
    assert dec_gap.capability_gap["bottleneck_key"] == "nvfp4_w4a8_kernel_missing"
    assert "capability gap" in dec_gap.rationale.lower()

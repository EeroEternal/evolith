"""Unit tests for Qwen4-Exp SAIL whole-engine capability_gap diagnostics, T2-5 campaign,
and sampler unconditional-full-sort AST guardrails."""

from __future__ import annotations

from pathlib import Path

from evolith.core.regime import RegimeOperatorShare
from evolith.xengine.campaigns import resolve_campaign, select_campaign
from evolith.xengine.formal_verifier import ClauseResult
from evolith.xengine.policy_pipeline import (
    SAIL_810E_ANTI_PATTERNS,
    audit_xengine_execution_path,
    diagnose_whole_engine_capability_gaps,
)
from evolith.xengine.sail_guards import (
    scan_sampler_unconditional_full_sort,
    verify_sampler_unconditional_full_sort,
)


def test_diagnose_whole_engine_capability_gaps_orders_and_attaches_810e_antipatterns() -> None:
    entries = [
        RegimeOperatorShare(
            regime_id="prefill_16k",
            op_name="qwen4_hc_prefill",
            step_us=360_000.0,
            total_regime_step_us=1_000_000.0,
        ),
        RegimeOperatorShare(
            regime_id="prefill_16k",
            op_name="qwen4_moe_prefill",
            step_us=200_000.0,
            total_regime_step_us=1_000_000.0,
        ),
        RegimeOperatorShare(
            regime_id="prefill_16k",
            op_name="qwen4_gdn_conv1d",
            step_us=140_000.0,
            total_regime_step_us=1_000_000.0,
        ),
        RegimeOperatorShare(
            regime_id="decode_t1",
            op_name="stochastic_sampler",
            step_us=1_500.0,
            total_regime_step_us=10_000.0,
        ),
        RegimeOperatorShare(
            regime_id="prefill_16k",
            op_name="qwen4_qsa_prefill",
            step_us=40_000.0,
            total_regime_step_us=1_000_000.0,
        ),
    ]
    gaps = diagnose_whole_engine_capability_gaps(entries, arch_tag="sail_810e", min_share=0.12)
    assert [g.op_family for g in gaps] == [
        "qwen4_hc_prefill",
        "qwen4_moe_prefill",
        "stochastic_sampler",
        "qwen4_gdn_conv1d",
    ]
    assert gaps[0].capability_gap == "replicated_rowwise_hc_across_tp_ranks"
    assert gaps[0].bottleneck_key == "sp_hyper_connection"
    moe_gap = gaps[1]
    assert any(
        ap.anti_pattern_id == "sail_810e_uncoalesced_fp32_atomic_moe_down"
        for ap in moe_gap.applicable_anti_patterns
    )
    assert any(
        ap.anti_pattern_id == "sail_810e_triton_persistent_while_breaks_pipelining"
        for ap in moe_gap.applicable_anti_patterns
    )
    assert any(
        ap.anti_pattern_id == "sail_810e_static_ep8_moe_without_eplb"
        for ap in moe_gap.applicable_anti_patterns
    )
    # SM120 arch tag should not attach 810E-specific anti-patterns.
    sm120_gaps = diagnose_whole_engine_capability_gaps(entries, arch_tag="sm120", min_share=0.12)
    assert all(len(g.applicable_anti_patterns) == 0 for g in sm120_gaps)
    assert len(SAIL_810E_ANTI_PATTERNS) >= 6


def test_sampling_graph_fallback_selects_t2_5_qwen4_sail_campaign() -> None:
    audit_payload = {
        "schema_version": "xengine.exec_audit.v1",
        "device_name": "PPU-ZW810E",
        "world_size": 8,
        "interconnect": "icn_p2p",
        "dispatch_observations": [],
        "bypassed_optimizations": [],
        "graph_audit": {
            "graph_hit_rate": 0.10,
            "eager_fallbacks": 90,
            "eager_fallback_reasons": {"decode_sampling_or_bucket_miss": 90},
        },
    }
    summary, observations = audit_xengine_execution_path(audit_payload)
    assert "stochastic_sampling" in summary.derived_bottleneck_keys
    assert any(obs.bottleneck_key == "stochastic_sampling" for obs in observations)

    decision = select_campaign("auto", observations=observations)
    assert decision.selected is not None
    assert decision.selected.campaign_id == "t2-5-qwen4-sail-longctx-prefill"
    assert resolve_campaign("qwen4-sail") is not None
    sm120_spec = resolve_campaign("qwen4-sm120")
    assert sm120_spec is not None
    assert sm120_spec.campaign_id == "t2-6-qwen4-sm120-mtp-qsa"
    assert "worker/xengine_worker/models/qwen4_sm120.py" in sm120_spec.allowed_roots
    assert "worker/xengine_worker/models/qwen4_mtp.py" in sm120_spec.allowed_roots


def test_sampler_unconditional_full_sort_ast_guard(tmp_path: Path) -> None:
    bad_src = """
import torch
def sample_tp8_logits(logits, temperatures, top_p, top_k):
    scaled = logits / temperatures
    sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
    return sorted_indices[:, 0]
"""
    hits = scan_sampler_unconditional_full_sort(bad_src, "worker/xengine_worker/sampler.py")
    assert len(hits) == 1
    assert "no_truncation_hint" in hits[0][1]

    good_src = """
import torch
def sample_tp8_logits(logits, temperatures, top_p, top_k, no_truncation_hint=False):
    scaled = logits / temperatures
    if no_truncation_hint:
        return torch.argmax(scaled, dim=-1)
    else:
        sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
        return sorted_indices[:, 0]
"""
    assert scan_sampler_unconditional_full_sort(good_src, "worker/xengine_worker/sampler.py") == []

    from evolith.xengine.formal_verifier import (
        MAX_SAFE_PP1_TOTAL_PXB_BYTES,
        MAX_SAFE_PP2_TOTAL_PXB_BYTES,
        MAX_SAFE_PXB_HBM_BYTES,
        _compute_formal_hashes,
    )

    hash_kw = dict(
        max_single_pxb_bytes=MAX_SAFE_PXB_HBM_BYTES,
        max_pp1_pxb_bytes=MAX_SAFE_PP1_TOTAL_PXB_BYTES,
        max_pp2_pxb_bytes=MAX_SAFE_PP2_TOTAL_PXB_BYTES,
        shm_rel_dir="worker/xengine_worker/kernels_sm120",
    )
    sampler_file = tmp_path / "worker/xengine_worker/sampler.py"
    sampler_file.parent.mkdir(parents=True)
    sampler_file.write_text(bad_src, encoding="utf-8")
    _, bad_tree_sha = _compute_formal_hashes(tmp_path, **hash_kw)
    clause_bad = verify_sampler_unconditional_full_sort(tmp_path, clause_cls=ClauseResult)
    assert clause_bad.verdict == "VIOLATION"
    assert not clause_bad.passed

    sampler_file.write_text(good_src, encoding="utf-8")
    _, good_tree_sha = _compute_formal_hashes(tmp_path, **hash_kw)
    assert bad_tree_sha != good_tree_sha
    clause_good = verify_sampler_unconditional_full_sort(tmp_path, clause_cls=ClauseResult)
    assert clause_good.verdict == "PASS"
    assert clause_good.passed

    # Verify against the sibling xengine repo if present in the parent workspace.
    xengine_root = Path(__file__).resolve().parents[2] / "xengine"
    if (xengine_root / "worker/xengine_worker/sampler.py").is_file():
        live_clause = verify_sampler_unconditional_full_sort(xengine_root, clause_cls=ClauseResult)
        assert live_clause.verdict == "PASS"
        assert live_clause.passed

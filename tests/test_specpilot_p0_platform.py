"""Unit and adversarial regression tests for Track 1 (SpecPilot P0 Platform Suite).

Covers:
1. Track 1A: Machine-wide CUDA-init anti-deadlock semaphore (`evolith.core.cuda_slot`)
   and remote flock wiring in `XEngineRemoteRunner`.
2. Track 1B: 3-Factor Roofline Ceiling Cost Model (`evolith.xengine.profiling`),
   ceiling-guided orthogonal fanout, and hardware reflection card integration.
3. Track 1C: Ring-0 `ForcedReplay` drift & T1-S audit, monotonic gate contract
   enforcement, 3-layer banned-simulation-env redline (`[Evolith-Env-01]`), and
   `knowledge_packs` Ring-1 declarative guards.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from evolith.core.cuda_slot import (
    CudaSlotConfig,
    acquire_cuda_slot,
    build_remote_flock_slot_snippet,
    cuda_init_slot,
    detect_foreign_boots,
    effective_rank,
    prune_stale_entries,
    queue_order,
    release_cuda_slot,
    slot_status,
)
from evolith.core.guard_dsl import evaluate_guard_on_patch, verify_guard_self_test
from evolith.core.knowledge_packs import load_knowledge_pack_guards
from evolith.core.patch_safety import BANNED_SIMULATION_ENV_KEYS, scan_banned_runtime_env
from evolith.xengine.execution_evidence import (
    MERGED_AUDIT_SCHEMAS,
    NEGATIVE_CONTROL_BANNED_ENV,
    evaluate_policy_execution_evidence,
)
from evolith.xengine.forced_replay import (
    ForcedReplayDivergence,
    ForcedReplayGateSpec,
    ForcedReplayRequestAudit,
    evaluate_forced_replay_audit,
    load_forced_replay_audits,
)
from evolith.xengine.gates import (
    build_gate_contract,
    evaluate_candidate,
    validate_monotonic_gate_contract,
)
from evolith.xengine.profiling import (
    PhaseSlice,
    PhaseWorkloadSpec,
    StepPhaseMap,
    build_hardware_reflection_card,
    compute_step_ceiling_model,
    format_ceiling_model_card,
)
from evolith.xengine.remote import XEngineRemoteRunner
from evolith.xengine.task import TierMetric, XEngineRSITask


def _make_task(tmp_path: Path, **overrides: Any) -> XEngineRSITask:
    params: dict[str, Any] = {
        "project_root": tmp_path,
        "source_repo": tmp_path / "source",
        "remote_host": "gpu-test-host",
        "repeats": 2,
        "verify_tiers": "t1:1:4:128:32",
        "screen_tiers": "s1:1:4:128:32",
        "min_geomean_gain": 0.01,
    }
    params.update(overrides)
    return XEngineRSITask(**params)


def _make_diff(rel_path: str, added_lines: list[str]) -> str:
    body = "\n".join(f"+{line}" for line in added_lines)
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"--- a/{rel_path}\n"
        f"+++ b/{rel_path}\n"
        f"@@ -1,2 +1,{len(added_lines) + 2} @@\n"
        f"{body}\n"
    )


def _valid_merged_audit(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": next(iter(MERGED_AUDIT_SCHEMAS)),
        "world_size": 2,
        "ranks_merged": [0, 1],
        "rank_coverage_complete": True,
        "policy_audit": {"applied": True, "policy_id": "pol-1"},
        "policy_audit_consistent": True,
        "policy_resolutions": [
            {
                "op_name": "moe_gemm",
                "stage": "serving",
                "regime": "decode_b1",
                "calls": 16,
                "calls_by_rank": {"0": 8, "1": 8},
                "default_backend": "stock",
                "resolved_backend": "tuned_sm120",
                "executed_backend": "tuned_sm120",
                "rule_matched": True,
                "ranks": [0, 1],
            }
        ],
    }
    if extra:
        payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# Track 1A: CUDA-Init Anti-Deadlock Semaphore
# ---------------------------------------------------------------------------


def test_cuda_slot_serializes_concurrent_acquirers_and_enforces_stagger(tmp_path: Path) -> None:
    cfg = CudaSlotConfig(
        concurrency=1,
        stagger_s=0.12,
        hold_max_s=10.0,
        short_hold_s=10.0,
        aging_s=60.0,
        foreign_s=0.0,
        lock_dir=str(tmp_path / "slot"),
    )
    events: list[tuple[str, float]] = []
    first_acquired = threading.Event()

    def _holder_one() -> None:
        with cuda_init_slot("boot-1", "screen", config=cfg, poll_s=0.02) as lease:
            assert lease.slot_id is not None
            events.append(("acquire-1", time.monotonic()))
            first_acquired.set()
            time.sleep(0.08)
            events.append(("release-1", time.monotonic()))

    def _holder_two() -> None:
        first_acquired.wait(timeout=2.0)
        with cuda_init_slot("boot-2", "screen", config=cfg, poll_s=0.02) as lease:
            assert lease.slot_id is not None
            events.append(("acquire-2", time.monotonic()))

    t1 = threading.Thread(target=_holder_one)
    t2 = threading.Thread(target=_holder_two)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    ev_map = dict(events)
    assert set(ev_map) == {"acquire-1", "release-1", "acquire-2"}
    assert ev_map["acquire-2"] >= ev_map["release-1"]
    assert ev_map["acquire-2"] - ev_map["acquire-1"] >= 0.10

    st = slot_status(config=cfg, proc_scanner=lambda: [])
    assert st["holders"] == {}
    assert len(st["recent"]) == 2


def test_cuda_slot_priority_aging_stale_reclamation_and_foreign_guard() -> None:
    now = 2000.0
    state: dict[str, Any] = {
        "holders": {
            "dead-1": {"pid": 999991, "pstart": "10", "granted": now - 5.0, "deadline": now + 60.0},
            "expired-2": {"pid": 1001, "pstart": "20", "granted": now - 300.0, "deadline": now - 1.0},
            "live-3": {"pid": 1002, "pstart": "30", "granted": now - 2.0, "deadline": now + 60.0},
        },
        "waiters": {
            "w-explore-old": {"pid": 1003, "pstart": "40", "class": "explore", "since": now - 1800.0},
            "w-screen-new": {"pid": 1004, "pstart": "41", "class": "screen", "since": now - 5.0},
            "w-verify-new": {"pid": 1005, "pstart": "42", "class": "cold_verify", "since": now - 2.0},
            "w-dead": {"pid": 999992, "pstart": "43", "class": "cold_verify", "since": now - 10.0},
        },
        "last_grant": now - 20.0,
        "recent": [],
    }
    alive_pids = {1001, 1002, 1003, 1004, 1005}
    prune_stale_entries(state, now, alive_fn=lambda pid, _ps: pid in alive_pids)

    assert set(state["holders"]) == {"live-3"}
    assert "w-dead" not in state["waiters"]
    reasons = {r["id"]: r["reason"] for r in state["recent"]}
    assert reasons["dead-1"] == "holder_died"
    assert reasons["expired-2"] == "max_hold"

    # Aging: explore (rank 4) aged by 1800s with aging_s=600 -> effective rank 1 (beats screen rank 2)
    assert effective_rank(state["waiters"]["w-explore-old"], now, aging_s=600.0) == 1
    ordered = queue_order(state, now, aging_s=600.0)
    assert ordered == ["w-verify-new", "w-explore-old", "w-screen-new"]

    # Foreign boot soft guard catches unslotted young GPU worker AND orphaned holder_died slot
    procs = [
        (5001, now - 10.0, None),
        (5002, now - 12.0, "dead-1"),
        (5003, now - 5.0, "live-3"),
        (5004, now - 200.0, None),
    ]
    foreign = detect_foreign_boots(state, procs, now=now, foreign_s=90.0)
    assert {f["pid"] for f in foreign} == {5001, 5002}


def test_cuda_slot_timeout_cleans_waiter_and_remote_flock_snippet_wiring(tmp_path: Path) -> None:
    cfg = CudaSlotConfig(
        concurrency=1,
        stagger_s=0.0,
        hold_max_s=60.0,
        short_hold_s=60.0,
        foreign_s=0.0,
        lock_dir=str(tmp_path / "slot_to"),
    )
    lease = acquire_cuda_slot("holder", "screen", config=cfg, proc_scanner=lambda: [])
    try:
        with pytest.raises(TimeoutError, match="cuda_slot timed out"):
            acquire_cuda_slot(
                "waiter",
                "explore",
                config=cfg,
                timeout_s=0.06,
                poll_s=0.02,
                proc_scanner=lambda: [],
            )
        st = slot_status(config=cfg, proc_scanner=lambda: [])
        assert st["waiters"] == []
    finally:
        release_cuda_slot(lease, reason="test_done")

    snippet = build_remote_flock_slot_snippet(
        lock_dir="/tmp/test_slot", stagger_s=12.0, slot_label="run-1"
    )
    assert "flock -x 9" in snippet
    assert "EVOLITH_SLOT_STAGGER=12" in snippet

    task_off = _make_task(tmp_path, enable_cuda_init_slot=False)
    script_off = XEngineRemoteRunner(task_off).benchmark_script(
        "src", "metrics.json", task_off.screen_tiers, 1, None
    )
    assert "flock -x 9" not in script_off

    task_on = _make_task(
        tmp_path,
        enable_cuda_init_slot=True,
        cuda_init_slot_dir="/tmp/custom_slot",
        cuda_init_slot_stagger_s=7.0,
    )
    script_on = XEngineRemoteRunner(task_on).benchmark_script(
        "src", "metrics.json", task_on.screen_tiers, 1, None
    )
    assert "flock -x 9" in script_on
    assert "/tmp/custom_slot" in script_on
    assert "EVOLITH_SLOT_STAGGER=7" in script_on


# ---------------------------------------------------------------------------
# Track 1B: 3-Factor Roofline Ceiling Cost Model
# ---------------------------------------------------------------------------


def test_three_factor_roofline_ceiling_model_exact_math_and_regimes() -> None:
    phase_map = StepPhaseMap(
        source="kineto",
        total_step_ms=10.0,
        gpu_active_ms=8.0,
        launch_gap_share=0.20,
        phases=(
            PhaseSlice(
                phase_id="moe_gemm",
                duration_ms=5.0,
                cost_share=0.50,
                niche_key="(plane=l1_kernel,focus=phase_moe_gemm)",
                suggested_roots=("worker/xengine_worker/kernels_sm120/moe_kernels.py",),
            ),
            PhaseSlice(
                phase_id="mla_swa_attn",
                duration_ms=3.0,
                cost_share=0.30,
                niche_key="(plane=l1_kernel,focus=phase_mla_swa_attn)",
                suggested_roots=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
            ),
            PhaseSlice(
                phase_id="launch_gap",
                duration_ms=2.0,
                cost_share=0.20,
                niche_key="(plane=l2_scheduler,focus=phase_launch_gap)",
                suggested_roots=("crates/xe-scheduler/src",),
            ),
        ),
    )
    # SM120 peak BW = 1792 GB/s, practical 90% = 1612.8 GB/s (1.6128e9 bytes/ms)
    # Set moe_gemm bytes = 1.6128e9 * 4.0 -> memory_floor = 4.0ms (obs=5.0ms, recoverable=1.0ms)
    # Set mla_swa_attn bytes = 1.6128e9 * 1.0 -> memory_floor = 1.0ms (obs=3.0ms, recoverable=2.0ms)
    workloads = [
        PhaseWorkloadSpec(phase_id="moe_gemm", bytes_moved=1.6128e9 * 4.0, flops=1e10),
        PhaseWorkloadSpec(phase_id="mla_swa_attn", bytes_moved=1.6128e9 * 1.0, flops=1e10),
    ]
    model = compute_step_ceiling_model(
        phase_map,
        hardware_arch="sm120",
        phase_workloads=workloads,
        observed_tau=4.0,
        target_tau=10.0,
    )

    assert model.algorithm_factor == pytest.approx(2.5, rel=1e-4)
    assert model.roofline_floor_ms == pytest.approx(5.0, rel=1e-4)
    assert model.kernel_factor == pytest.approx(8.0 / 5.0, rel=1e-4)
    assert model.overhead_factor == pytest.approx(10.0 / 8.0, rel=1e-4)
    assert model.total_ceiling_multiplier == pytest.approx(2.5 * 1.6 * 1.25, rel=1e-4)
    assert model.dominant_gap == "algorithmic_tau"
    assert model.modeled_kernel_coverage == pytest.approx(1.0, rel=1e-4)

    # Ceiling-guided fanout picks mla_swa_attn (2.0ms recoverable) over moe_gemm (1.0ms recoverable)
    # even though moe_gemm has higher raw cost_share (50% vs 30%).
    enriched = phase_map.model_copy(update={"ceiling_model": model})
    picked = enriched.select_orthogonal_fanout_phases(
        fanout=1,
        allowed_roots=(
            "worker/xengine_worker/kernels_sm120/moe_kernels.py",
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            "crates/xe-scheduler/src",
        ),
    )
    assert [p.phase_id for p in picked] == ["mla_swa_attn"]

    # Conservative fallback when no workload specs provided: kernel_factor == 1.0 (no phantom speedup)
    unmodeled = compute_step_ceiling_model(phase_map, hardware_arch="sm90")
    assert unmodeled.kernel_factor == pytest.approx(1.0, rel=1e-6)
    assert unmodeled.overhead_factor == pytest.approx(1.25, rel=1e-4)
    assert unmodeled.dominant_gap == "host_overhead"
    assert unmodeled.modeled_kernel_coverage == 0.0

    card = format_ceiling_model_card(model)
    assert "3-Factor Roofline Ceiling Model" in card
    assert "5.00x" in card
    assert "mla_swa_attn" in card


def test_reflection_card_renders_three_factor_ceiling_from_workloads_json(tmp_path: Path) -> None:
    bench_dir = tmp_path / "docs/benchmarks"
    bench_dir.mkdir(parents=True)
    (bench_dir / "step_roofline_workloads.json").write_text(
        json.dumps(
            {
                "target_tau": 6.0,
                "phases": [
                    {"phase_id": "moe_gemm", "bytes_moved": 1.6128e9 * 1.5, "flops": 1e10}
                ],
            }
        ),
        encoding="utf-8",
    )
    screen_path = tmp_path / "screen.json"
    screen_path.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "spec_c1",
                        "output_throughput_tok_s": 210.0,
                        "median_ttft_ms": 40.0,
                        "mean_tpot_ms": 4.7,
                        "mean_acceptance_length": 3.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pm = StepPhaseMap(
        source="kineto",
        total_step_ms=6.0,
        gpu_active_ms=5.0,
        phases=(
            PhaseSlice(
                phase_id="moe_gemm",
                duration_ms=5.0,
                cost_share=0.833,
                niche_key="(plane=l1_kernel,focus=phase_moe_gemm)",
            ),
            PhaseSlice(
                phase_id="launch_gap",
                duration_ms=1.0,
                cost_share=0.167,
                niche_key="(plane=l2_scheduler,focus=phase_launch_gap)",
            ),
        ),
    )
    card = build_hardware_reflection_card(tmp_path, screen_path, phase_map=pm)
    assert "[3-Factor Roofline Ceiling Model]" in card
    assert "tau=3.00->6.00" in card
    assert "kernel(3.33x" in card


# ---------------------------------------------------------------------------
# Track 1C: ForcedReplay Drift Audit, Banned Env Redline & Knowledge Guards
# ---------------------------------------------------------------------------


def test_forced_replay_audit_passes_clean_and_fails_closed_on_every_violation(
    tmp_path: Path,
) -> None:
    spec = ForcedReplayGateSpec(
        baseline_mismatch_noise_floor=0.002,
        max_mismatch_rate_delta=0.005,
        large_margin_gap_threshold=1.0,
        max_large_margin_mismatches=0,
        max_root_mismatches=0,
        min_replayed_tokens=100,
    )

    clean = [
        ForcedReplayRequestAudit(
            request_id="r1",
            ref_len=200,
            exact_matches=199,
            divergences=(
                ForcedReplayDivergence(position=42, own_token=10, ref_token=11, logit_gap=0.15),
            ),
            sampling_temperature=0.6,
            t1s_ks_statistic=0.02,
            t1s_p_value=0.35,
        )
    ]
    v_ok = evaluate_forced_replay_audit(clean, spec)
    assert v_ok.promotable is True
    assert v_ok.mismatch_rate == pytest.approx(0.005, rel=1e-6)

    # Empty fails closed
    assert evaluate_forced_replay_audit([], spec).promotable is False

    # Insufficient tokens fails closed
    short = [ForcedReplayRequestAudit(request_id="s", ref_len=20, exact_matches=20)]
    v_short = evaluate_forced_replay_audit(short, spec)
    assert v_short.promotable is False
    assert any("min_replayed_tokens" in r for r in v_short.reasons)

    # Large-margin mismatch (gap > 1.0) fails closed even if rate is tiny
    bad_margin = [
        ForcedReplayRequestAudit(
            request_id="m",
            ref_len=500,
            exact_matches=499,
            divergences=(
                ForcedReplayDivergence(position=7, own_token=99, ref_token=100, logit_gap=2.4),
            ),
        )
    ]
    v_margin = evaluate_forced_replay_audit(bad_margin, spec)
    assert v_margin.promotable is False
    assert v_margin.large_margin_mismatches == 1

    # Root mismatch fails closed
    bad_root = [
        ForcedReplayRequestAudit(
            request_id="rt",
            ref_len=200,
            exact_matches=200,
            root_mismatch_count=1,
        )
    ]
    assert evaluate_forced_replay_audit(bad_root, spec).promotable is False

    # Excess mismatch rate (> 0.7%) fails closed
    bad_rate = [ForcedReplayRequestAudit(request_id="hi", ref_len=200, exact_matches=195)]
    assert evaluate_forced_replay_audit(bad_rate, spec).promotable is False

    # T1-S temperature distribution violation fails closed
    bad_t1s = [
        ForcedReplayRequestAudit(
            request_id="t1s",
            ref_len=200,
            exact_matches=200,
            sampling_temperature=0.7,
            t1s_ks_statistic=0.12,
            t1s_p_value=0.001,
        )
    ]
    v_t1s = evaluate_forced_replay_audit(bad_t1s, spec)
    assert v_t1s.promotable is False
    assert any("T1-S" in r for r in v_t1s.reasons)

    # JSONL loader + full evaluate_candidate wiring
    jsonl_path = tmp_path / "forced-replay-audit.jsonl"
    jsonl_path.write_text(
        "\n".join(req.model_dump_json() for req in bad_margin) + "\n",
        encoding="utf-8",
    )
    loaded = load_forced_replay_audits(jsonl_path)
    assert len(loaded) == 1
    assert loaded[0].request_id == "m"

    parity_path = tmp_path / "verify-parity.json"
    parity_path.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    task = _make_task(
        tmp_path,
        forced_replay_audit_path=jsonl_path,
        forced_replay_spec=spec,
    )
    base = {
        "t1": [
            TierMetric(
                label="t1", repeat=r, output_throughput_tok_s=100.0, median_ttft_ms=10.0,
                mean_tpot_ms=10.0, p99_itl_ms=12.0,
            )
            for r in range(2)
        ]
    }
    cand = {
        "t1": [
            TierMetric(
                label="t1", repeat=r, output_throughput_tok_s=120.0, median_ttft_ms=9.0,
                mean_tpot_ms=8.0, p99_itl_ms=10.0,
            )
            for r in range(2)
        ]
    }
    decision = evaluate_candidate(base, cand, parity_path, task)
    assert decision.accepted is False
    assert any("[ForcedReplay]" in r for r in decision.reasons)
    assert (tmp_path / "forced-replay-verdict.json").is_file()


def test_forced_replay_spec_monotonic_gate_contract(tmp_path: Path) -> None:
    strict_task = _make_task(
        tmp_path,
        forced_replay_spec=ForcedReplayGateSpec(
            max_mismatch_rate_delta=0.005,
            max_large_margin_mismatches=0,
            min_replayed_tokens=128,
        ),
    )
    tighter_task = _make_task(
        tmp_path,
        forced_replay_spec=ForcedReplayGateSpec(
            max_mismatch_rate_delta=0.002,
            max_large_margin_mismatches=0,
            min_replayed_tokens=256,
        ),
    )
    relaxed_task = _make_task(
        tmp_path,
        forced_replay_spec=ForcedReplayGateSpec(
            max_mismatch_rate_delta=0.02,
            max_large_margin_mismatches=1,
            min_replayed_tokens=32,
        ),
    )
    dropped_task = _make_task(tmp_path, forced_replay_spec=None)

    c_strict, _ = build_gate_contract(strict_task)
    c_tighter, _ = build_gate_contract(tighter_task)
    c_relaxed, _ = build_gate_contract(relaxed_task)
    c_dropped, _ = build_gate_contract(dropped_task)

    assert validate_monotonic_gate_contract(c_strict, c_tighter) == (True, [])
    ok_relax, viol_relax = validate_monotonic_gate_contract(c_strict, c_relaxed)
    assert ok_relax is False
    assert len(viol_relax) == 3
    ok_drop, viol_drop = validate_monotonic_gate_contract(c_strict, c_dropped)
    assert ok_drop is False
    assert any("forced_replay_spec" in v for v in viol_drop)


def test_banned_simulation_env_redline_across_all_three_layers(tmp_path: Path) -> None:
    # Core scanner
    assert "XENGINE_SIMULATE_ACC_LEN" in BANNED_SIMULATION_ENV_KEYS
    assert scan_banned_runtime_env({"XENGINE_SIMULATE_ACC_LEN": "0"}, reject_any_presence=False) == []
    assert scan_banned_runtime_env(
        {"XENGINE_SIMULATE_ACC_LEN": "0"}, reject_any_presence=True
    ) == ["XENGINE_SIMULATE_ACC_LEN"]
    assert scan_banned_runtime_env(
        {"SGLANG_SIMULATE_ACC_LEN": "8"}, reject_any_presence=False
    ) == ["SGLANG_SIMULATE_ACC_LEN"]

    # Layer 1: XEngineRSITask blocks any banned simulation env key
    with pytest.raises(ValueError, match=r"\[Evolith-Env-01\]"):
        _make_task(tmp_path, worker_env_overrides={"XENGINE_SIMULATE_ACC_LEN": "6"})

    with pytest.raises(ValueError, match=r"\[Evolith-Env-01\]"):
        _make_task(tmp_path, worker_env_overrides={"SGLANG_SIMULATE_ACC_METHOD": "fixed"})

    # Layer 2: Policy execution evidence fails closed on active banned runtime_env
    clean_verdict = evaluate_policy_execution_evidence(
        _valid_merged_audit({"runtime_env": {"XENGINE_NUM_SPEC_TOKENS": "4"}}),
        expected_world_size=2,
        target_ops=("moe_gemm",),
    )
    assert clean_verdict.promotable is True

    poisoned_verdict = evaluate_policy_execution_evidence(
        _valid_merged_audit({"runtime_env": {"XENGINE_FAKE_SPEC_ACCEPT": "1"}}),
        expected_world_size=2,
        target_ops=("moe_gemm",),
    )
    assert poisoned_verdict.promotable is False
    assert NEGATIVE_CONTROL_BANNED_ENV in poisoned_verdict.negative_controls_triggered

    # Layer 3: Knowledge pack Ring-1 guards load, pass self-tests, and catch real diffs
    repo_root = Path(__file__).resolve().parents[1]
    guards = load_knowledge_pack_guards(repo_root, hardware_arch="sm120")
    by_id = {g.rule_id: g for g in guards}
    assert "DG-SPEC-BANNED-SIM-ENV-01" in by_id
    assert "DG-SM120-GDN-NO-TAILPAD-01" in by_id

    for rule_id in ("DG-SPEC-BANNED-SIM-ENV-01", "DG-SM120-GDN-NO-TAILPAD-01"):
        ok, msg = verify_guard_self_test(by_id[rule_id])
        assert ok is True, f"{rule_id}: {msg}"

    bad_env_diff = _make_diff(
        "worker/xengine_worker/spec_decode.py",
        ["if os.environ.get('SGLANG_SIMULATE_ACC_LEN'): return 8"],
    )
    assert len(evaluate_guard_on_patch(by_id["DG-SPEC-BANNED-SIM-ENV-01"], bad_env_diff)) == 1

    bad_gdn_diff = _make_diff(
        "worker/xengine_worker/kernels_sm120/gdn_chunk.py",
        ["y, h = chunk_gated_delta_rule(q, k, v, g, tail_pad=True)"],
    )
    assert len(evaluate_guard_on_patch(by_id["DG-SM120-GDN-NO-TAILPAD-01"], bad_gdn_diff)) == 1

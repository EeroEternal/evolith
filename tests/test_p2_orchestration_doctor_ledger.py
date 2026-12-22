"""Unit tests for Evolith P2: CPU async compile pool, SJF aging GPU queue, StagnationDoctor, and scoped ledger."""

from __future__ import annotations

import threading
from pathlib import Path

from evolith.core.cuda_slot import queue_order
from evolith.core.orchestration import AsyncCompilePool, CompileJobResult, SJFAgingQueue
from evolith.core.scoped_ledger import ExperienceScopeKey, ScopedExperienceLedger
from evolith.core.stagnation_doctor import StagnationDoctor, detect_systematic_baseline_drift


def test_cuda_slot_queue_order_applies_sjf_within_effective_rank() -> None:
    state = {
        "waiters": {
            "cold-long": {
                "class": "cold_verify",
                "since": 100.0,
                "estimated_duration_s": 300.0,
            },
            "hot-fast": {
                "class": "hot_reload",
                "since": 105.0,
                "estimated_duration_s": 25.0,
            },
            "hot-medium": {
                "class": "hot_screen",
                "since": 102.0,
                "estimated_duration_s": 40.0,
            },
            "explore-low": {
                "class": "explore",
                "since": 100.0,
                "estimated_duration_s": 10.0,
            },
        }
    }
    order = queue_order(state, now=110.0, aging_s=600.0)
    assert order == ["hot-fast", "hot-medium", "cold-long", "explore-low"]


def test_sjf_aging_queue_prioritizes_hot_sjf_without_starving_cold() -> None:
    now = [1000.0]

    def _clock() -> float:
        return now[0]

    q = SJFAgingQueue(
        hot_aging_s=60.0,
        cold_aging_s=60.0,
        hard_cold_aging_s=900.0,
        max_hot_streak_before_cold=2,
        clock=_clock,
    )
    q.put("cold-1", estimated_gpu_s=300.0, is_hot_eligible=False)
    q.put("hot-30s", estimated_gpu_s=30.0, is_hot_eligible=True)
    q.put("hot-15s", estimated_gpu_s=15.0, is_hot_eligible=True)
    q.put("hot-20s", estimated_gpu_s=20.0, is_hot_eligible=True)

    # First two pops pick shortest hot jobs first (15s, then 20s).
    first = q.pop(timeout_s=0.0)
    assert first is not None and first.candidate_id == "hot-15s"
    second = q.pop(timeout_s=0.0)
    assert second is not None and second.candidate_id == "hot-20s"
    assert q.hot_evals_since_cold == 2

    # Advance clock past cold_aging_s: after max_hot_streak=2, cold-1 MUST run ahead of hot-30s!
    now[0] += 70.0
    third = q.pop(timeout_s=0.0)
    assert third is not None and third.candidate_id == "cold-1"
    assert q.hot_evals_since_cold == 0

    fourth = q.pop(timeout_s=0.0)
    assert fourth is not None and fourth.candidate_id == "hot-30s"


def test_async_compile_pool_overlaps_cpu_and_filters_failures() -> None:
    pool = AsyncCompilePool(max_workers=2)
    started = threading.Event()
    release = threading.Event()

    def _compile_slow_cold() -> CompileJobResult:
        started.set()
        release.wait(timeout=2.0)
        return CompileJobResult(
            candidate_id="cand-cold",
            passed=True,
            cpu_wall_s=0.05,
            estimated_gpu_s=280.0,
            is_hot_eligible=False,
        )

    def _compile_fast_hot() -> CompileJobResult:
        return CompileJobResult(
            candidate_id="cand-hot",
            passed=True,
            cpu_wall_s=0.01,
            estimated_gpu_s=22.0,
            is_hot_eligible=True,
        )

    def _compile_broken() -> CompileJobResult:
        raise ValueError("syntax error in candidate")

    try:
        f_cold = pool.submit("cand-cold", _compile_slow_cold)
        assert started.wait(timeout=1.0)
        f_hot = pool.submit("cand-hot", _compile_fast_hot)
        f_bad = pool.submit("cand-bad", _compile_broken)

        # Fast hot candidate completes and enters GPU queue while slow cold build is still running!
        assert f_hot.result(timeout=2.0).passed
        bad_res = f_bad.result(timeout=2.0)
        assert not bad_res.passed
        assert "ValueError" in bad_res.error

        release.set()
        assert f_cold.result(timeout=2.0).passed

        # GPU queue orders hot ahead of cold, and never includes cand-bad.
        first = pool.gpu_queue.pop(timeout_s=0.1)
        second = pool.gpu_queue.pop(timeout_s=0.1)
        assert first is not None and first.candidate_id == "cand-hot"
        assert second is not None and second.candidate_id == "cand-cold"
        assert pool.gpu_queue.pop(timeout_s=0.0) is None

        st = pool.stats()
        assert st["submitted"] == 3
        assert st["passed_to_gpu"] == 2
        assert st["rejected_on_cpu"] == 1
    finally:
        pool.shutdown(wait=True)


def test_stagnation_doctor_diagnoses_baseline_drift_dead_code_and_knobs() -> None:
    doc = StagnationDoctor(streak_threshold=3)

    # Healthy (streak < 3)
    healthy = doc.diagnose(
        [{"status": "accepted", "measured_primary": 500.0}, {"status": "rejected", "measured_primary": 490.0}],
        accepted_val=500.0,
    )
    assert not healthy.stagnated
    assert healthy.root_cause_category == "healthy"

    # Systematic baseline drift
    drift_hist = [
        {"verdict": "reject", "measured_primary": v}
        for v in [971.0, 968.5, 973.0, 970.0]
    ]
    assert detect_systematic_baseline_drift(drift_hist, accepted_val=1000.0, direction="max")
    diag_drift = doc.diagnose(drift_hist, accepted_val=1000.0, direction="max")
    assert diag_drift.stagnated
    assert diag_drift.root_cause_category == "baseline_drift"
    assert diag_drift.recalibrate_accepted_baseline
    assert "Recalibrate" in diag_drift.render_directive_markdown()

    # Dead-code loop
    dead_hist = [
        {"status": "screen_rejected", "reason": "hot_reload[dead_edit]"},
        {"status": "screen_rejected", "reason": "0 runtime/graph calls"},
        {"status": "screen_rejected", "reason": "dead_symbol_blocked"},
    ]
    diag_dead = doc.diagnose(dead_hist)
    assert diag_dead.stagnated
    assert diag_dead.root_cause_category == "dead_code_loop"

    # Saturated launch knobs
    knob_hist = [
        {"status": "verify_rejected", "launch_overrides": {"--max-step-tokens": 8192}},
        {"status": "verify_rejected", "launch_overrides": {"--max-step-tokens": 16384}},
        {"status": "verify_rejected", "launch_overrides": {"--max-step-tokens": 4096}},
    ]
    diag_knob = doc.diagnose(knob_hist)
    assert diag_knob.stagnated
    assert diag_knob.root_cause_category == "param_saturated"
    assert "--max-step-tokens" in diag_knob.banned_knobs


def test_scoped_experience_ledger_prevents_cross_hardware_negative_transfer(
    tmp_path: Path,
) -> None:
    ledger = ScopedExperienceLedger(tmp_path / "scoped_experience.jsonl")
    scope_6000d = ExperienceScopeKey(
        engine="xengine", model="Qwen4-35B-A3B", hardware="sm120-6000d", tp_size=1
    )
    scope_910c = ExperienceScopeKey(
        engine="xengine", model="Qwen4-35B-A3B", hardware="ascend-910c", tp_size=8
    )

    ledger.record(
        scope_910c,
        candidate_id="cand-910c-fail",
        outcome="rejected",
        failure_category="hccl_deadlock",
        summary="AIV HCCL overlap deadlocked on 910C 40-AIV chip",
        symbols_or_files=("worker/xengine_worker/models/qwen4_ascend.py",),
    )
    ledger.record(
        scope_910c,
        candidate_id="cand-910c-win",
        outcome="accepted",
        summary="Eliminated host sync inside decode loop (+4.2%)",
        metric_delta_pct=4.2,
        transferable_mechanism="Remove per-step .item() host-device synchronization inside decode",
    )
    ledger.record(
        scope_6000d,
        candidate_id="cand-6000d-win",
        outcome="accepted",
        summary="Fused QK norm epilogue (+3.1%)",
        metric_delta_pct=3.1,
    )

    # Strict scope query on 6000D MUST NOT leak 910C HCCL failure!
    q_6000d = ledger.query(scope_6000d)
    assert [e.candidate_id for e in q_6000d] == ["cand-6000d-win"]
    ctx = ledger.render_prompt_context(scope_6000d)
    assert "cand-6000d-win" in ctx
    assert "hccl_deadlock" not in ctx

    # Opt-in transferable mechanisms only returns explicitly tagged accepted/repaired principles.
    xfer = ledger.query_transferable_mechanisms(exclude_scope=scope_6000d)
    assert [e.candidate_id for e in xfer] == ["cand-910c-win"]
    assert "host-device synchronization" in xfer[0].transferable_mechanism

    assert ledger.scope_counts() == {
        "xengine|qwen4-35b-a3b|ascend-910c|tp8": 2,
        "xengine|qwen4-35b-a3b|sm120-6000d|tp1": 1,
    }

"""CPU asynchronous compile/pre-validation pool and Fast-First SJF aging GPU queue.

Overlaps CPU-bound candidate work (AST checks, static guards, py_compile/cargo check,
hot-reload tier classification) behind active GPU evaluations, and schedules ready
candidates into the GPU consumer using Shortest-Job-First with anti-starvation aging
so 20–30s weight-resident hot-reloads run ahead of multi-minute cold restarts without
indefinitely starving cold verifications.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
from typing import Any

from pydantic import BaseModel, ConfigDict


class CandidateROIEstimate(BaseModel):
    """Expected net gain per GPU-hour used strictly for candidate ordering (Issue #151 §2.2).

    Never substitutes for Ring-0 correctness or cold-verification admission gates.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str
    expected_gain: float
    success_probability: float
    estimated_gpu_sec: float
    world_size: int
    estimated_gpu_hours: float
    expected_gain_per_gpu_hour: float
    reload_action: str = ""


def compute_candidate_roi_score(
    candidate_id: str,
    *,
    expected_gain: float,
    success_probability: float,
    estimated_gpu_sec: float,
    world_size: int = 1,
    reload_action: str = "",
) -> CandidateROIEstimate:
    """Compute `(expected_gain * success_probability) / estimated_gpu_hours` for scheduling priority."""
    gain = max(0.0, float(expected_gain))
    prob = min(1.0, max(0.0, float(success_probability)))
    gpu_sec = max(1.0, float(estimated_gpu_sec))
    ws = max(1, int(world_size))
    gpu_hours = (gpu_sec * float(ws)) / 3600.0
    roi = (gain * prob) / max(1e-6, gpu_hours)
    return CandidateROIEstimate(
        candidate_id=candidate_id,
        expected_gain=round(gain, 6),
        success_probability=round(prob, 6),
        estimated_gpu_sec=round(gpu_sec, 3),
        world_size=ws,
        estimated_gpu_hours=round(gpu_hours, 6),
        expected_gain_per_gpu_hour=round(roi, 6),
        reload_action=reload_action,
    )


def rank_candidates_by_roi(
    estimates: Sequence[CandidateROIEstimate],
) -> list[CandidateROIEstimate]:
    """Deterministically rank candidate ROI estimates descending by expected gain per GPU-hour."""
    return sorted(
        estimates,
        key=lambda e: (-e.expected_gain_per_gpu_hour, e.estimated_gpu_sec, e.candidate_id),
    )


@dataclass(frozen=True)
class QueuedGpuJob:
    """One CPU-validated candidate ready for GPU evaluation."""

    candidate_id: str
    estimated_gpu_s: float
    is_hot_eligible: bool
    seq: int
    enqueued_at: float
    payload: Any = None
    cpu_wall_s: float = 0.0
    roi_score: float = 0.0


@dataclass(frozen=True)
class CompileJobResult:
    """Outcome of running CPU pre-validation / compilation for one candidate."""

    candidate_id: str
    passed: bool
    cpu_wall_s: float
    estimated_gpu_s: float
    is_hot_eligible: bool
    error: str = ""
    payload: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SJFAgingQueue:
    """Thread-safe Fast-First Shortest-Job-First queue with anti-starvation aging.

    Scheduling policy:
    1. Weight-resident hot jobs (``is_hot_eligible=True``) are prioritized ahead of cold
       restarts, ordered by ``(estimated_gpu_s, seq)``.
    2. Anti-starvation aging:
       - Any hot job waiting ``>= hot_aging_s`` is served in FIFO order ahead of newer hot jobs.
       - Any cold job waiting ``>= cold_aging_s`` once ``hot_evals_since_cold >= max_hot_streak``
         (or waiting ``>= hard_cold_aging_s`` regardless of streak) is promoted so cold restarts
         never starve.
    """

    def __init__(
        self,
        *,
        hot_aging_s: float = 60.0,
        cold_aging_s: float = 60.0,
        hard_cold_aging_s: float = 900.0,
        max_hot_streak_before_cold: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._hot_aging_s = max(0.0, float(hot_aging_s))
        self._cold_aging_s = max(0.0, float(cold_aging_s))
        self._hard_cold_aging_s = max(self._cold_aging_s, float(hard_cold_aging_s))
        self._max_hot_streak = max(1, int(max_hot_streak_before_cold))
        self._clock = clock
        self._cond = threading.Condition()
        self._items: list[QueuedGpuJob] = []
        self._seq = 0
        self._hot_evals_since_cold = 0

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def hot_evals_since_cold(self) -> int:
        with self._cond:
            return self._hot_evals_since_cold

    def put(
        self,
        candidate_id: str,
        *,
        estimated_gpu_s: float,
        is_hot_eligible: bool,
        payload: Any = None,
        cpu_wall_s: float = 0.0,
    ) -> QueuedGpuJob:
        with self._cond:
            self._seq += 1
            job = QueuedGpuJob(
                candidate_id=candidate_id,
                estimated_gpu_s=max(0.0, float(estimated_gpu_s)),
                is_hot_eligible=bool(is_hot_eligible),
                seq=self._seq,
                enqueued_at=self._clock(),
                payload=payload,
                cpu_wall_s=max(0.0, float(cpu_wall_s)),
            )
            self._items.append(job)
            self._cond.notify()
            return job

    def _select_locked(self, now: float) -> QueuedGpuJob:
        hot_items = [x for x in self._items if x.is_hot_eligible]
        cold_items = [x for x in self._items if not x.is_hot_eligible]

        aged_hot = [x for x in hot_items if (now - x.enqueued_at) >= self._hot_aging_s]
        aged_cold = [
            x
            for x in cold_items
            if (now - x.enqueued_at) >= self._hard_cold_aging_s
            or (
                (now - x.enqueued_at) >= self._cold_aging_s
                and self._hot_evals_since_cold >= self._max_hot_streak
            )
        ]

        if aged_cold and (
            self._hot_evals_since_cold >= self._max_hot_streak
            or any((now - x.enqueued_at) >= self._hard_cold_aging_s for x in aged_cold)
        ):
            chosen = min(aged_cold, key=lambda x: x.seq)
        elif aged_hot:
            chosen = min(aged_hot, key=lambda x: x.seq)
        elif hot_items:
            chosen = min(hot_items, key=lambda x: (x.estimated_gpu_s, x.seq))
        else:
            chosen = min(cold_items, key=lambda x: (x.estimated_gpu_s, x.seq))

        self._items.remove(chosen)
        if chosen.is_hot_eligible:
            self._hot_evals_since_cold += 1
        else:
            self._hot_evals_since_cold = 0
        return chosen

    def pop(self, timeout_s: float | None = None) -> QueuedGpuJob | None:
        with self._cond:
            if not self._items:
                if timeout_s is not None and timeout_s <= 0.0:
                    return None
                deadline = None if timeout_s is None else (self._clock() + timeout_s)
                while not self._items:
                    if deadline is None:
                        self._cond.wait()
                    else:
                        rem = deadline - self._clock()
                        if rem <= 0.0:
                            return None
                        self._cond.wait(timeout=rem)
            return self._select_locked(self._clock())

    def snapshot_order(self) -> list[str]:
        with self._cond:
            return [
                j.candidate_id
                for j in sorted(
                    self._items,
                    key=lambda x: (
                        0 if x.is_hot_eligible else 1,
                        x.estimated_gpu_s,
                        x.seq,
                    ),
                )
            ]


class AsyncCompilePool:
    """Asynchronous CPU compile/pre-validation pool feeding an ``SJFAgingQueue``.

    Accepts candidate pre-validation tasks (AST checks, static boundary guards, cargo check,
    hot-reload classification) and runs them on background CPU worker threads while the GPU
    evaluates the active candidate. Passing jobs are automatically pushed into ``gpu_queue``;
    failing jobs are recorded and never consume GPU queue slots.
    """

    def __init__(
        self,
        *,
        max_workers: int = 2,
        gpu_queue: SJFAgingQueue | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_workers = max(1, int(max_workers))
        self.gpu_queue = gpu_queue or SJFAgingQueue(clock=clock)
        self._clock = clock
        self._pool = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="evolith-cpu-compile",
        )
        self._lock = threading.Lock()
        self._submitted = 0
        self._passed = 0
        self._rejected = 0
        self._total_cpu_wall_s = 0.0

    def submit(
        self,
        candidate_id: str,
        compile_fn: Callable[[], CompileJobResult],
    ) -> Future[CompileJobResult]:
        with self._lock:
            self._submitted += 1

        def _run() -> CompileJobResult:
            t0 = self._clock()
            try:
                res = compile_fn()
            except Exception as exc:
                dt = max(0.0, self._clock() - t0)
                res = CompileJobResult(
                    candidate_id=candidate_id,
                    passed=False,
                    cpu_wall_s=round(dt, 4),
                    estimated_gpu_s=0.0,
                    is_hot_eligible=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            with self._lock:
                self._total_cpu_wall_s += res.cpu_wall_s
                if res.passed:
                    self._passed += 1
                else:
                    self._rejected += 1
            if res.passed:
                self.gpu_queue.put(
                    res.candidate_id,
                    estimated_gpu_s=res.estimated_gpu_s,
                    is_hot_eligible=res.is_hot_eligible,
                    payload=res.payload,
                    cpu_wall_s=res.cpu_wall_s,
                )
            return res

        return self._pool.submit(_run)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_workers": self._max_workers,
                "submitted": self._submitted,
                "passed_to_gpu": self._passed,
                "rejected_on_cpu": self._rejected,
                "total_cpu_wall_s": round(self._total_cpu_wall_s, 4),
                "gpu_queue_depth": len(self.gpu_queue),
            }

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)

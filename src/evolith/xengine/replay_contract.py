"""Independent replay admission against the coordinator's pre-measurement contract."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

from evolith.xengine.agent_replay import validate_agent_replay_run

Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
Worker = Annotated[str, Field(pattern="^[A-Za-z0-9_.-]+$")]


class ReplayContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    workload_sha256: Digest
    tokenizer_sha256: Digest
    workers: tuple[Worker, ...] = Field(min_length=1)
    quiet_ms: PositiveInt
    window_ms: PositiveInt
    max_gap_ms: PositiveInt
    speculative_enabled: bool
    entry_mode: Literal["cold", "stationary"]

    @model_validator(mode="after")
    def unique_workers(self) -> ReplayContract:
        if len(set(self.workers)) != len(self.workers):
            raise ValueError("Duplicate replay workers")
        return self


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    time_ms: NonNegativeInt
    counters: dict[Worker, NonNegativeInt]
    queues: dict[Worker, NonNegativeInt]


class ReplayReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["agent-replay-v1"]
    run_id: str = Field(min_length=1)
    candidate_sha256: Digest
    workload_sha256: Digest
    tokenizer_sha256: Digest
    quiet: list[Frame] = Field(min_length=2)
    window: list[Frame] = Field(min_length=2)
    completed_requests: NonNegativeInt
    failed_requests: NonNegativeInt
    warmup_completed_requests: NonNegativeInt
    speculative_enabled: bool
    replay_context_mode: Literal["actual_output", "recorded_output"]
    entry_mode: Literal["cold", "stationary"]

    def check(self, spec: ReplayContract, run_id: str, source_hash: str) -> list[str]:
        if (self.run_id, self.candidate_sha256) != (run_id, source_hash):
            return ["Replay run or candidate digest mismatch"]
        if (self.speculative_enabled, self.entry_mode) != (
            spec.speculative_enabled,
            spec.entry_mode,
        ):
            return ["Replay mode differs from registered workload"]
        workers = set(spec.workers)
        for frame in self.quiet + self.window:
            if frame.counters.keys() != workers or frame.queues.keys() != workers:
                return ["Incomplete replay worker coverage"]
        for frames in (self.quiet, self.window):
            for a, b in zip(frames, frames[1:], strict=False):
                if not 0 < b.time_ms - a.time_ms <= spec.max_gap_ms:
                    return ["Non-monotone or sparse replay observations"]
        if self.quiet[-1].time_ms - self.quiet[0].time_ms < spec.quiet_ms:
            return ["Quiet period too short"]
        if self.window[-1].time_ms - self.window[0].time_ms != spec.window_ms:
            return ["Measurement duration differs from registered window"]
        gap = self.window[0].time_ms - self.quiet[-1].time_ms
        if gap < 0 or (spec.entry_mode == "cold" and gap > spec.max_gap_ms):
            return ["Invalid quiet-to-measurement transition"]
        if not any(self.window[-1].counters[w] > self.window[0].counters[w] for w in workers):
            return ["No measured worker activity"]
        result = validate_agent_replay_run(
            workload_sha256=self.workload_sha256,
            expected_workload_sha256=spec.workload_sha256,
            tokenizer_sha256=self.tokenizer_sha256,
            expected_tokenizer_sha256=spec.tokenizer_sha256,
            pre_run_queue_depths=[f.queues[w] for f in self.quiet for w in workers],
            pre_run_counter_deltas=[
                f.counters[w] - self.quiet[0].counters[w] for f in self.quiet for w in workers
            ],
            completed_requests=self.completed_requests,
            failed_requests=self.failed_requests,
            worker_request_counters={
                w: [f.counters[w] for f in self.quiet + self.window] for w in spec.workers
            },
            speculative_enabled=self.speculative_enabled,
            replay_context_mode=self.replay_context_mode,
            entry_mode=self.entry_mode,
            warmup_completed_requests=self.warmup_completed_requests,
        )
        return list(result.reasons)

"""Resident GPU Worker Pool, Guarded CUDAGraph Runner & 2PC `hot_apply` Executor (`P1-3`)."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from evolith.workbench.state_keeper import GuardedGraphRunner


class WorkbenchDaemonConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 18765
    runner_kind: str = "deepseek_v41"  # "deepseek_v41" | "micro_step" | "mock"
    world_size: int = 8
    worker_root: str = ""
    model_dir: str = ""
    shm_name: str = ""
    num_kv_pages: int = 2560
    allreduce_blocks: int = 8
    allreduce_threads: int = 256
    active_decode_buckets: tuple[int, ...] = (1, 16, 32)
    startup_timeout_sec: float = 900.0
    rpc_watchdog_timeout_sec: float = 30.0
    envelope_db_path: str = ""
    enable_cuda_init_slot: bool = True
    cuda_init_slot_dir: str = ""


class BucketScreenMetrics(BaseModel):
    bucket: int
    steps: int
    mean_step_us: float
    median_step_us: float
    p99_step_us: float
    throughput_tok_s: float
    sample_tokens: list[int] = Field(default_factory=list)


class InnerScreenReport(BaseModel):
    ok: bool
    elapsed_ms: float
    context_len: int
    geomean_tok_s: float
    eager_fallback_steps: int
    graph_guard_failures: int
    graph_replay_steps: int
    triton_recompilations: int
    buckets: list[BucketScreenMetrics] = Field(default_factory=list)


def recapture_dsv41_decode_buckets(runner: Any, buckets: Sequence[int]) -> dict[int, Any]:
    """Selectively recapture `torch.cuda.CUDAGraph` decode buckets on resident 475 GiB runner.

    Returns ONLY `{bucket: new_raw_cudagraph}` for the recaptured buckets so un-recaptured
    buckets retain their revoked `GuardedCudaGraphProxy` and fail-closed if accidentally invoked.
    """
    import torch
    import torch.distributed as dist
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import lock_workspace, unlock_workspace

    target_buckets = [int(b) for b in buckets if 0 < int(b) <= runner.max_graph_bucket]
    if not target_buckets:
        return {}

    unlock_workspace()
    pre_pw_hooks = getattr(runner, "_evolith_pre_pw_hooks", ())
    post_pw_hooks = getattr(runner, "_evolith_post_pw_hooks", ())
    for obj, attr, val in pre_pw_hooks:
        setattr(obj, attr, val)
    try:
        if getattr(runner, "_evolith_graph_pool", None) is None and runner.decode_graphs:
            any_g = next(iter(GuardedGraphRunner.unwrap_cuda_graphs(runner.decode_graphs).values()))
            if hasattr(any_g, "pool"):
                runner._evolith_graph_pool = any_g.pool()
        for b in target_buckets:
            runner.decode_graphs.pop(b, None)
        gc.collect()
        torch.cuda.empty_cache()
        runner._zero_all_caches()
        dist.barrier(group=runner.exchange_group)

        runner.mla_bt_gpu.zero_()
        runner.swa_bt_gpu.zero_()
        runner.comp_bt_gpu.fill_(runner.dummy_comp_block)
        runner.lookback_gpu.fill_(-1)
        runner.slot_mapping_gpu.fill_(-1)
        if runner._swa_pool is not None:
            runner.swa_slot_mapping_gpu.fill_(-1)
        runner.seq_lens_gpu.zero_()

        graph_pool = getattr(runner, "_evolith_graph_pool", None)
        if graph_pool is None:
            graph_pool = torch.cuda.graph_pool_handle()
            runner._evolith_graph_pool = graph_pool
        capture_stream = torch.cuda.Stream(device=runner.device)
        fresh_raw: dict[int, Any] = {}

        with torch.inference_mode():
            for b in target_buckets:
                runner.token_ids_gpu[:b].zero_()
                runner.positions_gpu[:b].zero_()
                runner.seq_lens_gpu[:b].fill_(1)
                runner.seq_lens_gpu[b:].zero_()
                runner.slot_mapping_gpu[:b].fill_(-1)
                sl_cpu = torch.ones(b, dtype=torch.int32)

                with torch.cuda.stream(capture_stream):
                    for w_idx in range(2):
                        attn_meta = runner._build_step_attn_metadata(
                            num_reqs=b,
                            num_tokens=b,
                            max_query_len=1,
                            max_seq_len=runner.decode_graph_max_seq_len,
                            qsl_gpu=runner.decode_qsl_gpu[: b + 1],
                            qsl_cpu=runner.decode_qsl_cpu[: b + 1],
                            seq_lens_gpu=runner.seq_lens_gpu[:b],
                            seq_lens_cpu=sl_cpu,
                            positions_gpu=runner.positions_gpu[:b],
                            slot_mapping_gpu=runner.slot_mapping_gpu[:b],
                            swa_slot_mapping_gpu=runner.swa_slot_mapping_gpu[:b],
                            is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                            for_capture=(w_idx == 0),
                        )
                        with set_forward_context(
                            attn_meta,
                            runner.vllm_config,
                            num_tokens=b,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        ):
                            if runner.pp_size > 1 and not runner.is_first_pp:
                                from vllm.sequence import IntermediateTensors

                                d_inter = IntermediateTensors(
                                    {
                                        "hidden_states": runner._pp_inter_hidden[:b],
                                        "pre_mix": runner._pp_inter_pre_mix[:b],
                                    }
                                )
                                hidden = runner.model(
                                    input_ids=runner.token_ids_gpu[:b],
                                    positions=runner.positions_gpu[:b],
                                    intermediate_tensors=d_inter,
                                    lookback_token_ids=runner.lookback_gpu,
                                )
                            else:
                                hidden = runner.model(
                                    input_ids=runner.token_ids_gpu[:b],
                                    positions=runner.positions_gpu[:b],
                                    lookback_token_ids=runner.lookback_gpu,
                                )
                            if runner.is_last_pp:
                                runner._sample_rows_into_argmax(hidden, None, b, all_ranks=True)
                            elif (
                                runner._pp_inter_hidden is not None
                                and runner._pp_inter_pre_mix is not None
                            ):
                                runner._pp_inter_hidden[:b].copy_(hidden["hidden_states"])
                                runner._pp_inter_pre_mix[:b].copy_(hidden["pre_mix"])
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)

                with torch.cuda.stream(capture_stream):
                    attn_meta = runner._build_step_attn_metadata(
                        num_reqs=b,
                        num_tokens=b,
                        max_query_len=1,
                        max_seq_len=runner.decode_graph_max_seq_len,
                        qsl_gpu=runner.decode_qsl_gpu[: b + 1],
                        qsl_cpu=runner.decode_qsl_cpu[: b + 1],
                        seq_lens_gpu=runner.seq_lens_gpu[:b],
                        seq_lens_cpu=sl_cpu,
                        positions_gpu=runner.positions_gpu[:b],
                        slot_mapping_gpu=runner.slot_mapping_gpu[:b],
                        swa_slot_mapping_gpu=runner.swa_slot_mapping_gpu[:b],
                        is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                        for_capture=True,
                    )
                capture_stream.synchronize()
                g = torch.cuda.CUDAGraph()
                with set_forward_context(
                    attn_meta,
                    runner.vllm_config,
                    num_tokens=b,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                ):
                    with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                        runner._build_step_attn_metadata(
                            num_reqs=b,
                            num_tokens=b,
                            max_query_len=1,
                            max_seq_len=runner.decode_graph_max_seq_len,
                            qsl_gpu=runner.decode_qsl_gpu[: b + 1],
                            qsl_cpu=runner.decode_qsl_cpu[: b + 1],
                            seq_lens_gpu=runner.seq_lens_gpu[:b],
                            seq_lens_cpu=sl_cpu,
                            positions_gpu=runner.positions_gpu[:b],
                            slot_mapping_gpu=runner.slot_mapping_gpu[:b],
                            swa_slot_mapping_gpu=runner.swa_slot_mapping_gpu[:b],
                            is_prefilling_cpu=runner.decode_is_prefilling_cpu[:b],
                            for_capture=False,
                        )
                        if runner.pp_size > 1 and not runner.is_first_pp:
                            from vllm.sequence import IntermediateTensors

                            d_inter = IntermediateTensors(
                                {
                                    "hidden_states": runner._pp_inter_hidden[:b],
                                    "pre_mix": runner._pp_inter_pre_mix[:b],
                                }
                            )
                            hidden = runner.model(
                                input_ids=runner.token_ids_gpu[:b],
                                positions=runner.positions_gpu[:b],
                                intermediate_tensors=d_inter,
                                lookback_token_ids=runner.lookback_gpu,
                            )
                        else:
                            hidden = runner.model(
                                input_ids=runner.token_ids_gpu[:b],
                                positions=runner.positions_gpu[:b],
                                lookback_token_ids=runner.lookback_gpu,
                            )
                        if runner.is_last_pp:
                            runner._sample_rows_into_argmax(hidden, None, b, all_ranks=True)
                        elif (
                            runner._pp_inter_hidden is not None
                            and runner._pp_inter_pre_mix is not None
                        ):
                            runner._pp_inter_hidden[:b].copy_(hidden["hidden_states"])
                            runner._pp_inter_pre_mix[:b].copy_(hidden["pre_mix"])
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)
                fresh_raw[b] = g

        runner._zero_all_caches()
        dist.barrier(group=runner.exchange_group)
        return fresh_raw
    finally:
        for obj, attr, val in post_pw_hooks:
            setattr(obj, attr, val)
        lock_workspace()


def top2_margin_consistent_rate(
    inc_tokens: Sequence[int],
    inc_logprobs: Sequence[float],
    inc_ru_tokens: Sequence[int],
    inc_ru_logprobs: Sequence[float],
    cand_tokens: Sequence[int],
    cand_logprobs: Sequence[float],
    cand_ru_tokens: Sequence[int] = (),
    cand_ru_logprobs: Sequence[float] = (),
    *,
    tie_margin: float = 1.5,
    logprob_atol: float = 5.0,
) -> float:
    """Compute top-2 tie-aware greedy parity rate between incumbent and candidate.

    - Confident positions (`inc_lp - inc_ru_lp > tie_margin`) MUST match `inc_tok == cand_tok`
      strictly and stay within `logprob_atol`.
    - Genuine BF16 near-ties (`inc_lp - inc_ru_lp <= tie_margin`) allow symmetric top-2 swap
      only when top-2 sets overlap (`cand_tok == inc_ru_tok` or `inc_tok == cand_ru_tok`)
      and `abs(inc_lp - cand_lp) <= logprob_atol`.
    """
    _ = cand_ru_logprobs
    if not inc_tokens:
        return 1.0
    consistent = 0
    for idx, (itok, ctok, ilp, clp) in enumerate(
        zip(inc_tokens, cand_tokens, inc_logprobs, cand_logprobs, strict=True)
    ):
        if abs(ilp - clp) > logprob_atol:
            continue
        if itok == ctok:
            consistent += 1
            continue
        if idx < len(inc_ru_tokens) and idx < len(inc_ru_logprobs):
            inc_margin = ilp - inc_ru_logprobs[idx]
            inc_top2 = {itok, inc_ru_tokens[idx]}
            cand_top2 = {ctok, cand_ru_tokens[idx]} if idx < len(cand_ru_tokens) else {ctok}
            if inc_margin <= tie_margin and bool(inc_top2 & cand_top2):
                consistent += 1
    return consistent / len(inc_tokens)


def inner_screen_consistency_rate(
    ref_screen: dict[str, Any],
    cand_screen: dict[str, Any],
    *,
    tie_margin: float = 1.5,
    logprob_atol: float = 5.0,
) -> float:
    """Compute sample-weighted `top2_margin_consistent_rate` across all screen buckets."""
    total_samples = 0
    total_ok = 0.0
    for rb, cb in zip(ref_screen.get("buckets", ()), cand_screen.get("buckets", ()), strict=True):
        n = len(rb.get("sample_tokens", ()))
        if n <= 0:
            continue
        r = top2_margin_consistent_rate(
            rb["sample_tokens"],
            rb["sample_logprobs"],
            rb.get("runner_up_tokens", ()),
            rb.get("runner_up_logprobs", ()),
            cb["sample_tokens"],
            cb["sample_logprobs"],
            cb.get("runner_up_tokens", ()),
            cb.get("runner_up_logprobs", ()),
            tie_margin=tie_margin,
            logprob_atol=logprob_atol,
        )
        total_samples += n
        total_ok += r * n
    return (total_ok / total_samples) if total_samples > 0 else 1.0


class _MockGraph:
    def __init__(self, scale_ref: list[float], bucket: int) -> None:
        self._scale_ref = scale_ref
        self._bucket = bucket

    def replay(self) -> float:
        return self._bucket * self._scale_ref[0]


class _MockGpuRunner:
    """Fast deterministic runner used for CPU/macOS daemon protocol & guard tests."""

    def __init__(self, rank: int, world_size: int, buckets: Sequence[int]) -> None:
        self.rank = rank
        self.world_size = world_size
        self.is_result_rank = rank == 0
        all_init_buckets = sorted({*buckets, 64})
        self.max_graph_bucket = max(all_init_buckets)
        self.latency_scale: list[float] = [1.0]
        self.token_bias: int = 0
        self.weight_array = np.ones(64, dtype=np.float32)
        self.kv_pool_bytes = 64 * 1024 * 1024
        self._kv_freed = False
        self.decode_graphs: dict[int, Any] = {
            int(b): _MockGraph(self.latency_scale, int(b)) for b in all_init_buckets
        }

    def zero_caches(self) -> None:
        pass

    def recapture(self, buckets: Sequence[int]) -> dict[int, Any]:
        return {int(b): _MockGraph(self.latency_scale, int(b)) for b in buckets}

    def run_prefill(
        self, _plan: Any, _header: Any
    ) -> tuple[list[tuple[int, int, float, int, float]], int]:
        return [], 250

    def run_decode(
        self, bucket: int, num_seqs: int, decode_pos: int
    ) -> tuple[list[tuple[int, int, float, int, float]], int]:
        if self._kv_freed:
            raise RuntimeError("KV pool is sleeping/released")
        self.decode_graphs[bucket].replay()
        exec_us = max(1, int(round((800.0 + 18.0 * bucket) * self.latency_scale[0])))
        outs = [
            (
                s,
                int(((s * 17 + decode_pos * 13 + 41) % 4096) + self.token_bias),
                float(-0.25 - 0.01 * (s % 8)),
                int(((s * 17 + decode_pos * 13 + 42) % 4096) + self.token_bias),
                float(-5.25 - 0.01 * (s % 8)),
            )
            for s in range(num_seqs)
        ]
        return (outs if self.is_result_rank else []), exec_us

    def free_kv_storage(self) -> int:
        if self._kv_freed:
            return 0
        self._kv_freed = True
        return self.kv_pool_bytes

    def restore_kv_storage(self) -> int:
        if not self._kv_freed:
            return 0
        self._kv_freed = False
        return self.kv_pool_bytes

    def vram_info_mib(self) -> tuple[int, int]:
        used = 59400 + (0 if self._kv_freed else 64)
        total = 85651
        return total - used, total

    def profile_stages(self, bucket: int) -> dict[str, Any]:
        if self._kv_freed:
            raise RuntimeError("KV pool is sleeping/released")
        scale = self.latency_scale[0]
        stages: dict[str, dict[str, Any]] = {
            "dsv4.b12x_moe_ffn": {
                "step_us": round((340.0 + 9.0 * bucket) * scale, 2),
                "calls": 40,
                "shapes": [[bucket, 5120]],
                "strides": [[5120, 1]],
                "dtype": "bfloat16",
            },
            "dsv4.mhc_allreduce": {
                "step_us": round((220.0 + 4.5 * bucket) * scale, 2),
                "calls": 80,
                "shapes": [[bucket, 5120], [bucket, 4, 5120]],
                "strides": [[5120, 1], [20480, 5120, 1]],
                "dtype": "bfloat16",
            },
            "dsv4.mla_dsa_attn": {
                "step_us": round((160.0 + 3.0 * bucket) * scale, 2),
                "calls": 40,
                "shapes": [[bucket, 5120]],
                "strides": [[5120, 1]],
                "dtype": "bfloat16",
            },
            "dsv4.lm_head_logits": {
                "step_us": round((38.0 + 0.8 * bucket) * scale, 2),
                "calls": 1,
                "shapes": [[bucket, 5120]],
                "strides": [[5120, 1]],
                "dtype": "bfloat16",
            },
            "dsv4.shm_top2_argmax": {
                "step_us": round((18.0 + 0.3 * bucket) * scale, 2),
                "calls": 1,
                "shapes": [[bucket, 16160]],
                "strides": [[16160, 1]],
                "dtype": "bfloat16",
            },
        }
        attr_sum = sum(float(v["step_us"]) for v in stages.values())
        return {
            "rank": self.rank,
            "instrumented_step_us": round(attr_sum + 24.0 * scale, 2),
            "stages": stages,
        }

    def close(self, *, abort: bool = False) -> None:
        _ = abort

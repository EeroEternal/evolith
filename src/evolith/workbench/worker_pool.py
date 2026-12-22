"""Resident GPU Worker Pool, Guarded CUDAGraph Runner & 2PC `hot_apply` Executor (`P1-3`)."""

from __future__ import annotations

import ctypes
import gc
import json
import math
import statistics
import struct
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from evolith.core.envelope import EnvelopeFailureLog
from evolith.core.patch_safety import PatchStats, scan_patch_boundaries
from evolith.core.surface import default_xengine_surface
from evolith.workbench.engine import MorphableWorkbenchEngine
from evolith.workbench.native_hotswap import CompiledNativeOp, ExternCOpLoader
from evolith.workbench.state_keeper import GuardedGraphRunner, StateKeeper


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
                                runner._sample_rows_into_argmax(
                                    hidden, None, b, all_ranks=True
                                )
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
                            runner._sample_rows_into_argmax(
                                hidden, None, b, all_ranks=True
                            )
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


class _RankResidentContext:
    """Per-rank resident state inside a spawned worker process (or in-process mock)."""

    def __init__(
        self,
        cfg: WorkbenchDaemonConfig,
        rank: int,
        dist_init_file: str,
        shm_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.rank = rank
        self.world_size = cfg.world_size
        self.shm_dir = shm_dir
        self.state_keeper = StateKeeper(rank=rank, world_size=cfg.world_size)
        self.state_keeper.reattach_scheduler_channel(cfg.shm_name)
        env_log = EnvelopeFailureLog(Path(cfg.envelope_db_path)) if cfg.envelope_db_path else None
        self.engine = MorphableWorkbenchEngine(
            default_xengine_surface(),
            state_keeper=self.state_keeper,
            graph_mode="required",
            graph_buckets=cfg.active_decode_buckets,
            envelope_log=env_log,
        )
        self._undo_fn: Callable[[], None] | None = None
        self._prev_catalog_ops: dict[str, Callable[..., Any]] | None = None
        self._native_loader = ExternCOpLoader(Path(dist_init_file).parent / "native_cache")
        self._bridge: Any = None
        self._kv_storage_records: list[tuple[Any, int]] = []
        self._watched_triton: list[tuple[str, Any]] = []
        self._triton_recompiles: int = 0

        self._prof_state: dict[str, Any] | None = None
        if cfg.runner_kind == "mock":
            self.runner: Any = _MockGpuRunner(rank, cfg.world_size, cfg.active_decode_buckets)
            self.state_keeper.register_buffer(
                "weights",
                self.runner.weight_array,
                nbytes=int(59_400 * 1024 * 1024),
                persistent_across_sleep=True,
            )
            self.state_keeper.register_buffer(
                "shm_collectives",
                {"pxb": True},
                nbytes=256 * 1024 * 1024,
                persistent_across_sleep=True,
            )
            self.state_keeper.register_buffer(
                "kv_pools",
                {"active": True},
                nbytes=self.runner.kv_pool_bytes,
                persistent_across_sleep=False,
                wake_factory=lambda: {"active": True},
            )
            self._bind_and_wrap_graphs(self.runner.decode_graphs)
        elif cfg.runner_kind == "deepseek_v41":
            self._init_dsv41(dist_init_file)
        else:
            raise ValueError(f"Unsupported runner_kind `{cfg.runner_kind}`")

    def _init_dsv41(self, dist_init_file: str) -> None:
        if self.cfg.worker_root and self.cfg.worker_root not in sys.path:
            sys.path.insert(0, self.cfg.worker_root)
        import torch
        from xengine_worker.models.deepseek_v41 import DeepSeekV41StepRunner
        from xengine_worker.numa_pin import pin_process_to_device_numa
        from xengine_worker.shm_bridge import ShmBridge

        orig_install_pw = getattr(DeepSeekV41StepRunner, "_install_piecewise_hooks", None)
        if callable(orig_install_pw) and not getattr(
            DeepSeekV41StepRunner, "_evolith_pw_wrapped", False
        ):

            def _saving_install_pw(runner_self: Any) -> None:
                saved_pre: list[tuple[Any, str, Any]] = []
                lang_m = getattr(runner_self.model, "language_model", runner_self.model)
                inner_m = getattr(lang_m, "model", lang_m)
                eh = getattr(inner_m, "engram_hash", None)
                if eh is not None and hasattr(eh, "forward"):
                    saved_pre.append((eh, "forward", eh.forward))
                for lyr in getattr(inner_m, "layers", ()):
                    attn = getattr(lyr, "attn", None)
                    if attn is not None:
                        for attr in ("_prepare_and_attn", "_prepare_and_attn_fn"):
                            if hasattr(attn, attr):
                                saved_pre.append((attn, attr, getattr(attn, attr)))
                orig_install_pw(runner_self)
                runner_self._evolith_pre_pw_hooks = saved_pre
                runner_self._evolith_post_pw_hooks = [
                    (obj, attr, getattr(obj, attr)) for obj, attr, _ in saved_pre
                ]

            DeepSeekV41StepRunner._install_piecewise_hooks = _saving_install_pw
            DeepSeekV41StepRunner._evolith_pw_wrapped = True

        pin_process_to_device_numa(self.rank)
        self._bridge = ShmBridge(name=self.cfg.shm_name)
        self.runner = DeepSeekV41StepRunner(
            model_dir=Path(self.cfg.model_dir),
            rank=self.rank,
            bridge=self._bridge,
            dist_init_file=dist_init_file,
            allreduce_name=f"{self.cfg.shm_name}_ar",
            allreduce_blocks=self.cfg.allreduce_blocks,
            allreduce_threads=self.cfg.allreduce_threads,
            num_kv_pages=self.cfg.num_kv_pages,
        )

        weight_bytes = sum(
            int(t.numel() * t.element_size())
            for t in chain(self.runner.model.parameters(), self.runner.model.buffers())
        )
        shm_bytes = 0
        for attr in ("shm_ar", "shm_ar_tbo", "shm_ar_decode", "shm_ag"):
            comm = getattr(self.runner, attr, None)
            if comm is not None:
                cap = int(
                    getattr(comm, "capacity_elements", getattr(comm, "capacity_input_elements", 0))
                )
                shm_bytes += cap * 2

        seen_ptrs: set[int] = set()
        kv_bytes = 0
        for raw_t in getattr(self.runner, "_kv_raw_buffers", []):
            st = raw_t.untyped_storage()
            sid = int(st._cdata) if hasattr(st, "_cdata") else id(st)
            if sid not in seen_ptrs:
                seen_ptrs.add(sid)
                nb = int(st.nbytes())
                self._kv_storage_records.append((st, nb))
                kv_bytes += nb

        self.state_keeper.register_buffer(
            "weights",
            self.runner.model,
            nbytes=weight_bytes,
            persistent_across_sleep=True,
        )
        self.state_keeper.register_buffer(
            "shm_collectives",
            {"shm_ar": self.runner.shm_ar},
            nbytes=shm_bytes,
            persistent_across_sleep=True,
        )
        self.state_keeper.register_buffer(
            "kv_pools",
            self.runner._kv_raw_buffers,
            nbytes=kv_bytes,
            persistent_across_sleep=False,
            wake_factory=lambda: self.runner._kv_raw_buffers,
        )

        try:
            from xengine_worker.kernels_sm120.moe_router import dsv41_sqrt_softplus_topk_kernel
            from xengine_worker.kernels_sm120.norm_quant import (
                rmsnorm_quantize_mxfp8_group32_kernel,
            )

            self._watched_triton.extend(
                [
                    ("norm_mxfp8", rmsnorm_quantize_mxfp8_group32_kernel),
                    ("router_dsv41", dsv41_sqrt_softplus_topk_kernel),
                ]
            )
        except ImportError:
            pass
        extra = getattr(self.runner, "watched_triton_kernels", None)
        if callable(extra):
            self._watched_triton.extend(extra())
        for _kname, kern in self._watched_triton:
            orig_compile = getattr(kern, "_do_compile", None)
            if callable(orig_compile) and not getattr(kern, "_evolith_spied", False):
                def _make_spy(fn: Callable[..., Any]) -> Callable[..., Any]:
                    def _wrapped(*a: Any, **kw: Any) -> Any:
                        self._triton_recompiles += 1
                        return fn(*a, **kw)
                    return _wrapped

                kern._do_compile = _make_spy(orig_compile)
                kern._evolith_spied = True

        if self.runner.decode_graphs:
            any_raw = next(iter(GuardedGraphRunner.unwrap_cuda_graphs(self.runner.decode_graphs).values()))
            if hasattr(any_raw, "pool"):
                self.runner._evolith_graph_pool = any_raw.pool()
        self._bind_and_wrap_graphs(self.runner.decode_graphs, replace_all=True)
        torch.cuda.synchronize(self.runner.device)

    def _bind_and_wrap_graphs(
        self, fresh_raw_graphs: dict[int, Any], *, replace_all: bool = False
    ) -> None:
        prov = self.engine.bind_step_runner(
            "models.runner",
            self.runner,
            lambda rows, x: (rows, x),
        )
        wrapped_subset = self.engine.graph_runner.wrap_cuda_graphs(
            fresh_raw_graphs,
            provisions=(prov,),
            buffers=self.state_keeper.all_buffers(),
            catalog=self.engine.catalog,
        )
        if replace_all:
            self.runner.decode_graphs = wrapped_subset
        else:
            merged = dict(self.runner.decode_graphs)
            merged.update(wrapped_subset)
            self.runner.decode_graphs = merged

    def vram_stats_mib(self) -> dict[str, int]:
        if self.cfg.runner_kind == "mock":
            free_m, total_m = self.runner.vram_info_mib()
        else:
            import torch

            free_b, total_b = torch.cuda.mem_get_info(self.runner.device)
            free_m = int(free_b // (1024 * 1024))
            total_m = int(total_b // (1024 * 1024))
        return {
            "rank": self.rank,
            "used_mib": total_m - free_m,
            "free_mib": free_m,
            "total_mib": total_m,
        }

    def status_payload(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "vram": self.vram_stats_mib(),
            "sleeping": self.state_keeper.sleeping,
            "active_version": self.engine.tx.active_version,
            "scheduler_attach_epoch": self.state_keeper.scheduler_attach_epoch,
            "attached_shm_channel": self.state_keeper.attached_shm_channel,
            "resident_bytes": self.state_keeper.resident_bytes,
            "buffers": [
                {
                    "name": b.name,
                    "nbytes": b.nbytes,
                    "generation": b.generation,
                    "fills": b.fills,
                    "released": b.released,
                }
                for b in self.state_keeper.all_buffers()
            ],
            "triton_recompilations": self._triton_recompiles,
            "graph_telemetry": self.engine.graph_runner.telemetry(),
        }

    def execute_published_step(
        self,
        *,
        step_id: int,
        is_decode: bool,
        bucket: int,
        num_seqs: int,
        decode_pos: int,
    ) -> tuple[list[tuple[int, int, float, int, float]], int]:
        if self.cfg.runner_kind == "mock":
            if not is_decode:
                return self.runner.run_prefill(None, None)
            return self.runner.run_decode(bucket, num_seqs, decode_pos)

        plan = self._bridge.plan(step_id)
        header = plan.header()
        launched = self.runner.launch(plan, header)
        seq_results, gpu_exec_us = self.runner.finish(launched)
        outs: list[tuple[int, int, float, int, float]] = []
        if self.runner.is_result_rank:
            for r in seq_results:
                lp = struct.unpack("<f", struct.pack("<I", r.accepted_logprob_bits & 0xFFFF_FFFF))[
                    0
                ]
                ru_lp = struct.unpack(
                    "<f", struct.pack("<I", r.runner_up_logprob_bits & 0xFFFF_FFFF)
                )[0]
                outs.append(
                    (
                        int(r.req_slot),
                        int(r.accepted_token),
                        float(lp),
                        int(r.runner_up_token),
                        float(ru_lp),
                    )
                )
        return outs, int(gpu_exec_us)

    def zero_all_caches(self) -> None:
        if self.cfg.runner_kind == "mock":
            self.runner.zero_caches()
        else:
            import torch
            import torch.distributed as dist

            self.runner._zero_all_caches()
            self.runner.mla_bt_gpu.zero_()
            self.runner.swa_bt_gpu.zero_()
            self.runner.comp_bt_gpu.fill_(self.runner.dummy_comp_block)
            self.runner.lookback_gpu.fill_(-1)
            self.runner.slot_mapping_gpu.fill_(-1)
            if self.runner._swa_pool is not None:
                self.runner.swa_slot_mapping_gpu.fill_(-1)
                if hasattr(self.runner._swa_pool, "reset"):
                    self.runner._swa_pool.reset()
            self.runner.seq_lens_gpu.zero_()
            self.runner.query_start_loc_gpu.zero_()
            if hasattr(self.runner, "slot_lb_gpu"):
                self.runner.slot_lb_gpu.fill_(-1)
            if hasattr(self.runner, "slot_last_tok_gpu"):
                self.runner.slot_last_tok_gpu.zero_()
            torch.cuda.synchronize(self.runner.device)
            dist.barrier(group=self.runner.exchange_group)

    def run_inner_screen_rank(self, cmd: dict[str, Any]) -> dict[str, Any]:
        from unittest.mock import patch

        buckets = [int(b) for b in cmd["buckets"]]
        context_len = int(cmd["context_len"])
        warmup_steps = int(cmd["warmup_steps"])
        prefill_step_ids: list[int] = [int(x) for x in cmd["prefill_step_ids"]]
        decode_schedule: dict[str, list[tuple[int, int]]] = cmd["decode_schedule"]

        self.zero_all_caches()
        recomp_count = 0
        with ExitStack() as stack:
            spies = []
            for _kname, kern in self._watched_triton:
                if hasattr(kern, "_do_compile"):
                    spies.append(
                        stack.enter_context(
                            patch.object(kern, "_do_compile", wraps=kern._do_compile)
                        )
                    )

            for sid in prefill_step_ids:
                self.execute_published_step(
                    step_id=sid,
                    is_decode=False,
                    bucket=0,
                    num_seqs=0,
                    decode_pos=0,
                )

            bucket_rows: list[dict[str, Any]] = []
            for b in buckets:
                sched = decode_schedule[str(b)]
                for sid, dpos in sched[:warmup_steps]:
                    self.execute_published_step(
                        step_id=sid,
                        is_decode=True,
                        bucket=b,
                        num_seqs=b,
                        decode_pos=dpos,
                    )

                before_replays = self.engine.graph_runner.graph_replay_steps
                step_times_us: list[int] = []
                first_tokens: list[int] = []
                first_logprobs: list[float] = []
                for idx, (sid, dpos) in enumerate(sched[warmup_steps:]):
                    outs, exec_us = self.execute_published_step(
                        step_id=sid,
                        is_decode=True,
                        bucket=b,
                        num_seqs=b,
                        decode_pos=dpos,
                    )
                    step_times_us.append(exec_us)
                    if idx == 0 and outs:
                        first_tokens = [t for _, t, _, _, _ in outs[: min(8, len(outs))]]
                        first_logprobs = [lp for _, _, lp, _, _ in outs[: min(8, len(outs))]]

                after_replays = self.engine.graph_runner.graph_replay_steps
                expected_replays = len(sched[warmup_steps:])
                if after_replays - before_replays != expected_replays:
                    missed = expected_replays - (after_replays - before_replays)
                    self.engine.graph_runner.eager_fallback_steps += max(1, missed)
                    raise RuntimeError(
                        f"TRACE_CUDA_GRAPH_REQUIRED: bucket={b} expected {expected_replays} "
                        f"guarded CUDAGraph replays, observed {after_replays - before_replays}"
                    )

                mean_us = float(statistics.fmean(step_times_us))
                median_us = float(statistics.median(step_times_us))
                sorted_us = sorted(step_times_us)
                p99_idx = min(len(sorted_us) - 1, max(0, math.ceil(0.99 * len(sorted_us)) - 1))
                p99_us = float(sorted_us[p99_idx])
                bucket_rows.append(
                    {
                        "bucket": b,
                        "steps": expected_replays,
                        "mean_step_us": round(mean_us, 2),
                        "median_step_us": round(median_us, 2),
                        "p99_step_us": round(p99_us, 2),
                        "throughput_tok_s": round((b * 1_000_000.0) / max(mean_us, 1e-6), 2),
                        "sample_tokens": first_tokens,
                        "sample_logprobs": first_logprobs,
                    }
                )
            recomp_count = sum(s.call_count for s in spies)

        return {
            "rank": self.rank,
            "triton_recompilations": recomp_count,
            "graph_telemetry": self.engine.graph_runner.telemetry(),
            "buckets": bucket_rows,
            "context_len": context_len,
        }

    def apply_candidate_rank(self, cmd: dict[str, Any]) -> dict[str, Any]:
        candidate_id = str(cmd.get("candidate_id", "wb-cand"))
        changed_files = tuple(str(x) for x in cmd.get("changed_files", ()))
        changed_config_keys = tuple(str(x) for x in cmd.get("changed_config_keys", ()))
        patch_text = str(cmd.get("patch_text", ""))
        hook_code = str(cmd.get("hook_code", ""))
        compiled_native = cmd.get("compiled_native_op")
        recapture_buckets = [int(b) for b in cmd.get("recapture_buckets", self.cfg.active_decode_buckets)]
        refit_weight = bool(cmd.get("refit_weights", False))
        watchdog_sec = float(cmd.get("watchdog_timeout_sec", 15.0))

        if patch_text.strip() and changed_files:
            findings = scan_patch_boundaries(
                PatchStats(
                    patch=patch_text.encode("utf-8"),
                    changed_lines=sum(
                        1
                        for ln in patch_text.splitlines()
                        if (ln.startswith("+") and not ln.startswith("+++"))
                        or (ln.startswith("-") and not ln.startswith("---"))
                    ),
                    changed_files=changed_files,
                )
            )
            blocking = [f.message for f in findings if f.severity == "blocking"]
            if blocking:
                return {
                    "committed": False,
                    "rolled_back": False,
                    "failure_kind": "redteam_blocked",
                    "failure_detail": "; ".join(blocking),
                    "active_version": self.engine.tx.active_version,
                }

        prev_undo = self._undo_fn
        pre_apply_catalog_ops = self.engine.catalog.snapshot_ops()
        new_undo_holder: list[Callable[[], None] | None] = [None]

        def _mut_fn(_eng: MorphableWorkbenchEngine) -> None:
            if isinstance(compiled_native, dict):
                comp = CompiledNativeOp(
                    op_name=str(compiled_native["op_name"]),
                    symbol_name=str(compiled_native["symbol_name"]),
                    content_hash=str(compiled_native["content_hash"]),
                    so_path=Path(str(compiled_native["so_path"])),
                    backend=str(compiled_native.get("backend", "cuda")),
                )
                native_fn = self._native_loader.bind_symbol_in_process(
                    comp,
                    argtypes=tuple(compiled_native.get("argtypes", ())),
                    restype=compiled_native.get("restype", "i32"),
                )
                self.engine.catalog.register(comp.op_name, native_fn)
            if hook_code.strip():
                ns: dict[str, Any] = {}
                exec(compile(hook_code, f"<workbench:{candidate_id}>", "exec"), ns)
                apply_fn = ns.get("apply")
                if not callable(apply_fn):
                    raise ValueError("`hook_code` must define `def apply(runner, engine): ...`")
                undo_cb = apply_fn(self.runner, self.engine)
                if callable(undo_cb):
                    new_undo_holder[0] = undo_cb

        refit_map = {"weights": lambda w: w} if refit_weight else None
        res = self.engine.hot_apply(
            candidate_id=candidate_id,
            changed_files=changed_files,
            changed_config_keys=changed_config_keys,
            patch_text=patch_text,
            mutation_fn=_mut_fn,
            refit_buffers=refit_map,
            watchdog_timeout_sec=watchdog_sec,
        )
        if not res.committed:
            if new_undo_holder[0] is not None:
                try:
                    new_undo_holder[0]()
                except Exception:
                    pass
            return res.model_dump(mode="json")

        try:
            raw_graphs = (
                self.runner.recapture(recapture_buckets)
                if self.cfg.runner_kind == "mock"
                else recapture_dsv41_decode_buckets(self.runner, recapture_buckets)
            )
            self._bind_and_wrap_graphs(raw_graphs)
        except Exception as exc:
            if new_undo_holder[0] is not None:
                try:
                    new_undo_holder[0]()
                except Exception:
                    pass
            raw_graphs = (
                self.runner.recapture(recapture_buckets)
                if self.cfg.runner_kind == "mock"
                else recapture_dsv41_decode_buckets(self.runner, recapture_buckets)
            )
            self._bind_and_wrap_graphs(raw_graphs)
            return {
                "committed": False,
                "rolled_back": True,
                "rung": int(res.rung),
                "active_version": self.engine.tx.active_version,
                "recaptured_graphs": False,
                "failure_kind": "recapture_error",
                "failure_detail": str(exc),
                "blast_radius": res.blast_radius.model_dump(mode="json"),
            }

        self._prev_undo_for_shadow = prev_undo
        self._prev_catalog_ops = pre_apply_catalog_ops
        self._undo_fn = new_undo_holder[0]
        return res.model_dump(mode="json")

    def rollback_last_committed_rank(self, recapture_buckets: Sequence[int]) -> None:
        if self._undo_fn is not None:
            self._undo_fn()
            self._undo_fn = getattr(self, "_prev_undo_for_shadow", None)
        if self._prev_catalog_ops is not None:
            self.engine.catalog.restore_ops(self._prev_catalog_ops)
            self._prev_catalog_ops = None
        raw_graphs = (
            self.runner.recapture(recapture_buckets)
            if self.cfg.runner_kind == "mock"
            else recapture_dsv41_decode_buckets(self.runner, recapture_buckets)
        )
        self._bind_and_wrap_graphs(raw_graphs)

    def sleep_rank(self) -> dict[str, Any]:
        before = self.vram_stats_mib()
        if self.cfg.runner_kind == "mock":
            self.runner.free_kv_storage()
            self.state_keeper.sleep()
        else:
            import torch
            import torch.distributed as dist

            self.runner.decode_graphs = {}
            self.runner.piecewise_graphs.clear()
            self.runner.verify_graphs.clear()
            gc.collect()
            for st, _nb in self._kv_storage_records:
                st.resize_(0)
            self.state_keeper.sleep()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.runner.device)
            dist.barrier(group=self.runner.exchange_group)
        after = self.vram_stats_mib()
        return {
            "rank": self.rank,
            "freed_vram_mib": max(0, before["used_mib"] - after["used_mib"]),
            "vram_after": after,
        }

    def wake_rank(self, recapture_buckets: Sequence[int]) -> dict[str, Any]:
        before = self.vram_stats_mib()
        if self.cfg.runner_kind == "mock":
            self.runner.restore_kv_storage()
            self.state_keeper.wake()
            raw_graphs = self.runner.recapture(recapture_buckets)
            self._bind_and_wrap_graphs(raw_graphs)
        else:
            import torch
            import torch.distributed as dist

            for st, orig_nb in self._kv_storage_records:
                st.resize_(orig_nb)
            for raw_t in getattr(self.runner, "_kv_raw_buffers", []):
                raw_t.zero_()
            self.state_keeper.wake()
            torch.cuda.synchronize(self.runner.device)
            dist.barrier(group=self.runner.exchange_group)
            raw_graphs = recapture_dsv41_decode_buckets(self.runner, recapture_buckets)
            self._bind_and_wrap_graphs(raw_graphs)
        after = self.vram_stats_mib()
        return {
            "rank": self.rank,
            "restored_vram_mib": max(0, after["used_mib"] - before["used_mib"]),
            "kv_generation": self.state_keeper.get_buffer("kv_pools").generation,
            "vram_after": after,
        }

    def reattach_shm_rank(self, new_shm_name: str) -> dict[str, Any]:
        if self.cfg.runner_kind != "mock":
            from xengine_worker.shm_bridge import ShmBridge

            old_bridge = self._bridge
            new_bridge = ShmBridge(name=new_shm_name)
            self._bridge = new_bridge
            self.runner.bridge = new_bridge
            if old_bridge is not None:
                old_bridge.close()
        epoch = self.state_keeper.reattach_scheduler_channel(new_shm_name)
        return {
            "rank": self.rank,
            "scheduler_attach_epoch": epoch,
            "attached_shm_channel": new_shm_name,
        }

    def begin_profile_mode_rank(self, bucket: int) -> None:
        self._end_profile_cleanup_if_needed()
        if self.cfg.runner_kind == "mock":
            self._prof_state = {"bucket": bucket, "mock": True}
            return

        import torch
        import torch.distributed as dist
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.workspace import lock_workspace, unlock_workspace

        runner = self.runner
        if bucket not in runner.decode_graphs:
            raise ValueError(f"Bucket {bucket} is not an active decode graph bucket")

        cudart: ctypes.CDLL | None = None
        for lib_name in ("libcudart.so", "libcudart.so.12", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                cand_lib = ctypes.CDLL(lib_name)
                if hasattr(cand_lib, "cudaEventRecordWithFlags"):
                    cand_lib.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
                    cand_lib.cudaEventCreate.restype = ctypes.c_int
                    cand_lib.cudaEventRecordWithFlags.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_uint,
                    ]
                    cand_lib.cudaEventRecordWithFlags.restype = ctypes.c_int
                    cand_lib.cudaEventElapsedTime.argtypes = [
                        ctypes.POINTER(ctypes.c_float),
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                    ]
                    cand_lib.cudaEventElapsedTime.restype = ctypes.c_int
                    cand_lib.cudaEventDestroy.argtypes = [ctypes.c_void_p]
                    cand_lib.cudaEventDestroy.restype = ctypes.c_int
                    cudart = cand_lib
                    break
            except OSError:
                continue
        if cudart is None:
            raise RuntimeError("libcudart.so with cudaEventRecordWithFlags not found")

        created_raw_events: list[ctypes.c_void_p] = []

        def _new_ext_event() -> ctypes.c_void_p:
            ev = ctypes.c_void_p()
            rc = cudart.cudaEventCreate(ctypes.byref(ev))
            if rc != 0:
                raise RuntimeError(f"cudaEventCreate failed with code={rc}")
            created_raw_events.append(ev)
            return ev

        def _rec_ext_event(ev: ctypes.c_void_p, stream_handle: int) -> None:
            # `cudaEventRecordExternal = 0x01` records an external EVENT_RECORD graph node
            # inside `torch.cuda.graph(...)` that can be queried via `cudaEventElapsedTime`
            # after each `prof_g.replay()` with zero Python eager skew!
            rc = cudart.cudaEventRecordWithFlags(
                ev, ctypes.c_void_p(int(stream_handle)), ctypes.c_uint(1)
            )
            if rc != 0:
                raise RuntimeError(f"cudaEventRecordWithFlags(external) failed with code={rc}")

        pre_pw_hooks = getattr(runner, "_evolith_pre_pw_hooks", ())
        post_pw_hooks = getattr(runner, "_evolith_post_pw_hooks", ())

        saved_attrs: list[tuple[Any, str, bool, Any]] = []
        saved_globals: list[tuple[dict[str, Any], str, Any]] = []
        wrapped_cache: dict[int, Callable[..., Any]] = {}
        active_depth = [0]
        record_ext_flag = [False]
        capture_meta_flag = [False]
        stage_meta: dict[str, dict[str, Any]] = {}
        captured_ext_pairs: dict[str, list[tuple[ctypes.c_void_p, ctypes.c_void_p]]] = {}
        whole_ext_pair: list[tuple[ctypes.c_void_p, ctypes.c_void_p]] = []
        active_capture_stream_handle = [0]

        def _capture_sig(stage_key: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            if stage_key in stage_meta:
                return
            tensors = [
                a
                for a in (*args, *kwargs.values())
                if isinstance(a, torch.Tensor) and a.ndim >= 1
            ][:2]
            if tensors:
                stage_meta[stage_key] = {
                    "shapes": [[int(d) for d in t.shape] for t in tensors],
                    "strides": [[int(d) for d in t.stride()] for t in tensors],
                    "dtype": str(tensors[0].dtype).replace("torch.", ""),
                }

        def _make_wrapper(orig_fn: Callable[..., Any], stage_key: str) -> Callable[..., Any]:
            cached = wrapped_cache.get(id(orig_fn))
            if cached is not None:
                return cached

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if active_depth[0] > 0:
                    return orig_fn(*args, **kwargs)
                if capture_meta_flag[0]:
                    _capture_sig(stage_key, args, kwargs)
                if not record_ext_flag[0]:
                    active_depth[0] += 1
                    try:
                        return orig_fn(*args, **kwargs)
                    finally:
                        active_depth[0] -= 1
                sh = active_capture_stream_handle[0]
                ev_s = _new_ext_event()
                ev_e = _new_ext_event()
                _rec_ext_event(ev_s, sh)
                active_depth[0] += 1
                try:
                    return orig_fn(*args, **kwargs)
                finally:
                    active_depth[0] -= 1
                    _rec_ext_event(ev_e, sh)
                    captured_ext_pairs.setdefault(stage_key, []).append((ev_s, ev_e))

            wrapped_cache[id(orig_fn)] = _wrapped
            return _wrapped

        def _patch_attr(obj: Any, attr: str, stage_key: str) -> None:
            if obj is None or not hasattr(obj, attr):
                return
            inst_dict = getattr(obj, "__dict__", {})
            had_inst = isinstance(inst_dict, dict) and (attr in inst_dict)
            orig_val = getattr(obj, attr)
            if not callable(orig_val):
                return
            saved_attrs.append((obj, attr, had_inst, orig_val))
            setattr(obj, attr, _make_wrapper(orig_val, stage_key))

        def _patch_global(gdict: dict[str, Any], key: str, stage_key: str) -> None:
            if key not in gdict or not callable(gdict[key]):
                return
            orig_val = gdict[key]
            saved_globals.append((gdict, key, orig_val))
            gdict[key] = _make_wrapper(orig_val, stage_key)

        unlock_workspace()
        for obj, attr, val in pre_pw_hooks:
            setattr(obj, attr, val)
        prof_g: Any = None
        try:
            if getattr(runner, "_evolith_graph_pool", None) is None and runner.decode_graphs:
                any_g = next(
                    iter(GuardedGraphRunner.unwrap_cuda_graphs(runner.decode_graphs).values())
                )
                if hasattr(any_g, "pool"):
                    runner._evolith_graph_pool = any_g.pool()
            runner.decode_graphs.pop(bucket, None)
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

            lang_m = getattr(runner.model, "language_model", runner.model)
            inner_m = getattr(lang_m, "model", lang_m)
            layers = list(getattr(inner_m, "layers", ()))

            _patch_attr(runner, "_build_step_attn_metadata", "dsv4.attn_meta_prep")
            eh = getattr(inner_m, "engram_hash", None)
            if eh is not None:
                _patch_attr(eh, "forward", "dsv4.engram_lookup")
            for lyr in layers:
                if getattr(lyr, "engram", None) is not None:
                    _patch_attr(lyr.engram, "forward", "dsv4.engram_lookup")
                if getattr(lyr, "attn", None) is not None:
                    _patch_attr(lyr.attn, "forward", "dsv4.mla_dsa_attn")
                ffn_mod = getattr(lyr, "ffn", None) or getattr(lyr, "mlp", None)
                if ffn_mod is not None:
                    _patch_attr(ffn_mod, "forward", "dsv4.b12x_moe_ffn")

            seen_gdicts: dict[int, dict[str, Any]] = {}
            for mod_obj in (inner_m, *layers):
                fwd = getattr(type(mod_obj), "forward", None)
                gd = getattr(fwd, "__globals__", None)
                if isinstance(gd, dict):
                    seen_gdicts[id(gd)] = gd
            for gd in seen_gdicts.values():
                _patch_global(gd, "mhc_shifted_post_pre", "dsv4.mhc_allreduce")
                _patch_global(gd, "mhc_post_tilelang", "dsv4.mhc_allreduce")

            _patch_attr(runner.model, "compute_logits_local", "dsv4.lm_head_logits")
            if getattr(runner, "argmax_channel", None) is not None:
                _patch_attr(
                    runner.argmax_channel,
                    "gather_top2_from_logits",
                    "dsv4.shm_top2_argmax",
                )

            graph_pool = getattr(runner, "_evolith_graph_pool", None) or torch.cuda.graph_pool_handle()
            capture_stream = torch.cuda.Stream(device=runner.device)
            active_capture_stream_handle[0] = int(capture_stream.cuda_stream)

            runner.token_ids_gpu[:bucket].zero_()
            runner.positions_gpu[:bucket].zero_()
            runner.seq_lens_gpu[:bucket].fill_(1)
            runner.seq_lens_gpu[bucket:].zero_()
            runner.slot_mapping_gpu[:bucket].fill_(-1)
            sl_cpu = torch.ones(bucket, dtype=torch.int32)

            with torch.inference_mode():
                with torch.cuda.stream(capture_stream):
                    for w_idx in range(2):
                        capture_meta_flag[0] = w_idx == 0
                        record_ext_flag[0] = False
                        attn_meta = runner._build_step_attn_metadata(
                            num_reqs=bucket,
                            num_tokens=bucket,
                            max_query_len=1,
                            max_seq_len=runner.decode_graph_max_seq_len,
                            qsl_gpu=runner.decode_qsl_gpu[: bucket + 1],
                            qsl_cpu=runner.decode_qsl_cpu[: bucket + 1],
                            seq_lens_gpu=runner.seq_lens_gpu[:bucket],
                            seq_lens_cpu=sl_cpu,
                            positions_gpu=runner.positions_gpu[:bucket],
                            slot_mapping_gpu=runner.slot_mapping_gpu[:bucket],
                            swa_slot_mapping_gpu=runner.swa_slot_mapping_gpu[:bucket],
                            is_prefilling_cpu=runner.decode_is_prefilling_cpu[:bucket],
                            for_capture=(w_idx == 0),
                        )
                        with set_forward_context(
                            attn_meta,
                            runner.vllm_config,
                            num_tokens=bucket,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                        ):
                            if runner.pp_size > 1 and not runner.is_first_pp:
                                from vllm.sequence import IntermediateTensors

                                d_inter = IntermediateTensors(
                                    {
                                        "hidden_states": runner._pp_inter_hidden[:bucket],
                                        "pre_mix": runner._pp_inter_pre_mix[:bucket],
                                    }
                                )
                                hidden = runner.model(
                                    input_ids=runner.token_ids_gpu[:bucket],
                                    positions=runner.positions_gpu[:bucket],
                                    intermediate_tensors=d_inter,
                                    lookback_token_ids=runner.lookback_gpu,
                                )
                            else:
                                hidden = runner.model(
                                    input_ids=runner.token_ids_gpu[:bucket],
                                    positions=runner.positions_gpu[:bucket],
                                    lookback_token_ids=runner.lookback_gpu,
                                )
                            if runner.is_last_pp:
                                runner._sample_rows_into_argmax(hidden, None, bucket, all_ranks=True)
                            elif (
                                runner._pp_inter_hidden is not None
                                and runner._pp_inter_pre_mix is not None
                            ):
                                runner._pp_inter_hidden[:bucket].copy_(hidden["hidden_states"])
                                runner._pp_inter_pre_mix[:bucket].copy_(hidden["pre_mix"])
                capture_meta_flag[0] = False
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)

                with torch.cuda.stream(capture_stream):
                    attn_meta = runner._build_step_attn_metadata(
                        num_reqs=bucket,
                        num_tokens=bucket,
                        max_query_len=1,
                        max_seq_len=runner.decode_graph_max_seq_len,
                        qsl_gpu=runner.decode_qsl_gpu[: bucket + 1],
                        qsl_cpu=runner.decode_qsl_cpu[: bucket + 1],
                        seq_lens_gpu=runner.seq_lens_gpu[:bucket],
                        seq_lens_cpu=sl_cpu,
                        positions_gpu=runner.positions_gpu[:bucket],
                        slot_mapping_gpu=runner.slot_mapping_gpu[:bucket],
                        swa_slot_mapping_gpu=runner.swa_slot_mapping_gpu[:bucket],
                        is_prefilling_cpu=runner.decode_is_prefilling_cpu[:bucket],
                        for_capture=True,
                    )
                capture_stream.synchronize()

                prof_g = torch.cuda.CUDAGraph()
                ws_ev = _new_ext_event()
                we_ev = _new_ext_event()
                whole_ext_pair.append((ws_ev, we_ev))
                with set_forward_context(
                    attn_meta,
                    runner.vllm_config,
                    num_tokens=bucket,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                ):
                    with torch.cuda.graph(prof_g, pool=graph_pool, stream=capture_stream):
                        _rec_ext_event(ws_ev, active_capture_stream_handle[0])
                        record_ext_flag[0] = True
                        runner._build_step_attn_metadata(
                            num_reqs=bucket,
                            num_tokens=bucket,
                            max_query_len=1,
                            max_seq_len=runner.decode_graph_max_seq_len,
                            qsl_gpu=runner.decode_qsl_gpu[: bucket + 1],
                            qsl_cpu=runner.decode_qsl_cpu[: bucket + 1],
                            seq_lens_gpu=runner.seq_lens_gpu[:bucket],
                            seq_lens_cpu=sl_cpu,
                            positions_gpu=runner.positions_gpu[:bucket],
                            slot_mapping_gpu=runner.slot_mapping_gpu[:bucket],
                            swa_slot_mapping_gpu=runner.swa_slot_mapping_gpu[:bucket],
                            is_prefilling_cpu=runner.decode_is_prefilling_cpu[:bucket],
                            for_capture=False,
                        )
                        if runner.pp_size > 1 and not runner.is_first_pp:
                            from vllm.sequence import IntermediateTensors

                            d_inter = IntermediateTensors(
                                {
                                    "hidden_states": runner._pp_inter_hidden[:bucket],
                                    "pre_mix": runner._pp_inter_pre_mix[:bucket],
                                }
                            )
                            hidden = runner.model(
                                input_ids=runner.token_ids_gpu[:bucket],
                                positions=runner.positions_gpu[:bucket],
                                intermediate_tensors=d_inter,
                                lookback_token_ids=runner.lookback_gpu,
                            )
                        else:
                            hidden = runner.model(
                                input_ids=runner.token_ids_gpu[:bucket],
                                positions=runner.positions_gpu[:bucket],
                                lookback_token_ids=runner.lookback_gpu,
                            )
                        if runner.is_last_pp:
                            runner._sample_rows_into_argmax(hidden, None, bucket, all_ranks=True)
                        elif (
                            runner._pp_inter_hidden is not None
                            and runner._pp_inter_pre_mix is not None
                        ):
                            runner._pp_inter_hidden[:bucket].copy_(hidden["hidden_states"])
                            runner._pp_inter_pre_mix[:bucket].copy_(hidden["pre_mix"])
                        record_ext_flag[0] = False
                        _rec_ext_event(we_ev, active_capture_stream_handle[0])
                capture_stream.synchronize()
                runner._zero_all_caches()
                dist.barrier(group=runner.exchange_group)
        finally:
            record_ext_flag[0] = False
            capture_meta_flag[0] = False
            for gdict, gkey, gorig in reversed(saved_globals):
                gdict[gkey] = gorig
            for obj, attr, had_inst, orig_val in reversed(saved_attrs):
                if had_inst:
                    setattr(obj, attr, orig_val)
                else:
                    try:
                        delattr(obj, attr)
                    except AttributeError:
                        setattr(obj, attr, orig_val)
            for obj, attr, val in post_pw_hooks:
                setattr(obj, attr, val)
            lock_workspace()

        runner.decode_graphs[bucket] = prof_g
        self._prof_state = {
            "mock": False,
            "bucket": bucket,
            "cudart": cudart,
            "prof_g": prof_g,
            "created_raw_events": created_raw_events,
            "captured_ext_pairs": captured_ext_pairs,
            "whole_ext_pair": whole_ext_pair[0],
            "stage_meta": stage_meta,
            "per_step_whole_us": [],
            "per_stage_step_us": {},
        }

    def exec_profiled_step_rank(self, cmd: dict[str, Any]) -> None:
        st = getattr(self, "_prof_state", None)
        if st is None:
            raise RuntimeError("Profile mode has not been initialized on worker rank")
        bucket = int(cmd["bucket"])
        num_seqs = int(cmd.get("num_seqs", bucket))
        sid = int(cmd["step_id"])
        dpos = int(cmd["decode_pos"])
        if st.get("mock"):
            self.execute_published_step(
                step_id=sid,
                is_decode=True,
                bucket=bucket,
                num_seqs=num_seqs,
                decode_pos=dpos,
            )
            return

        import torch

        rec = bool(cmd.get("record_events", False))
        with torch.inference_mode():
            self.execute_published_step(
                step_id=sid,
                is_decode=True,
                bucket=bucket,
                num_seqs=num_seqs,
                decode_pos=dpos,
            )
        if rec:
            torch.cuda.synchronize(self.runner.device)
            cudart: ctypes.CDLL = st["cudart"]
            ms_val = ctypes.c_float(0.0)
            ws_ev, we_ev = st["whole_ext_pair"]
            if cudart.cudaEventElapsedTime(ctypes.byref(ms_val), ws_ev, we_ev) == 0:
                st["per_step_whole_us"].append(float(ms_val.value) * 1000.0)
            for sk, ev_pairs in st["captured_ext_pairs"].items():
                tot_us = 0.0
                for es, ee in ev_pairs:
                    if cudart.cudaEventElapsedTime(ctypes.byref(ms_val), es, ee) == 0:
                        tot_us += float(ms_val.value) * 1000.0
                st["per_stage_step_us"].setdefault(sk, []).append(tot_us)

    def _end_profile_cleanup_if_needed(self) -> dict[str, Any] | None:
        st = getattr(self, "_prof_state", None)
        if st is None:
            return None
        self._prof_state = None
        bucket = int(st["bucket"])
        if st.get("mock"):
            return self.runner.profile_stages(bucket)

        import torch

        runner = self.runner
        cudart: ctypes.CDLL = st["cudart"]
        runner.decode_graphs.pop(bucket, None)
        del st["prof_g"]
        torch.cuda.synchronize(runner.device)
        for ev in st["created_raw_events"]:
            cudart.cudaEventDestroy(ev)

        raw_graphs = recapture_dsv41_decode_buckets(runner, self.cfg.active_decode_buckets)
        self._bind_and_wrap_graphs(raw_graphs)

        stages_out: dict[str, Any] = {}
        stage_meta = st["stage_meta"]
        ext_pairs = st["captured_ext_pairs"]
        for sk, vals in st["per_stage_step_us"].items():
            meta = stage_meta.get(sk, {})
            stages_out[sk] = {
                "step_us": round(float(statistics.median(vals)), 2),
                "calls": len(ext_pairs.get(sk, ())),
                "shapes": meta.get("shapes", [[bucket]]),
                "strides": meta.get("strides", []),
                "dtype": meta.get("dtype", "bfloat16"),
            }
        per_step_whole_us = st["per_step_whole_us"]
        med_whole = (
            round(float(statistics.median(per_step_whole_us)), 2)
            if per_step_whole_us
            else round(sum(float(v["step_us"]) for v in stages_out.values()), 2)
        )
        return {
            "rank": self.rank,
            "instrumented_step_us": med_whole,
            "stages": stages_out,
        }

    def end_profile_mode_rank(self) -> dict[str, Any]:
        out = self._end_profile_cleanup_if_needed()
        if out is None:
            raise RuntimeError("Profile mode was not active")
        return out

    def close(self, *, abort: bool = False) -> None:
        try:
            self.runner.close(abort=abort)
        finally:
            if self._bridge is not None:
                self._bridge.close()


def _worker_process_main(
    rank: int,
    cfg_dict: dict[str, Any],
    dist_init_file: str,
    shm_dir_str: str,
    cmd_q: Any,
    resp_q: Any,
) -> None:
    cfg = WorkbenchDaemonConfig(**cfg_dict)
    ctx: _RankResidentContext | None = None
    try:
        ctx = _RankResidentContext(cfg, rank, dist_init_file, Path(shm_dir_str))
        resp_q.put({"ok": True, "event": "ready", "status": ctx.status_payload()})
        while True:
            cmd = cmd_q.get()
            op = cmd.get("op")
            if op == "shutdown":
                ctx.close(abort=False)
                ctx = None
                resp_q.put({"ok": True, "rank": rank})
                return
            try:
                if op == "status":
                    resp_q.put({"ok": True, "data": ctx.status_payload()})
                elif op == "zero_caches":
                    ctx.zero_all_caches()
                    resp_q.put({"ok": True, "rank": rank})
                elif op == "exec_step":
                    outs, exec_us = ctx.execute_published_step(
                        step_id=int(cmd["step_id"]),
                        is_decode=bool(cmd["is_decode"]),
                        bucket=int(cmd["bucket"]),
                        num_seqs=int(cmd["num_seqs"]),
                        decode_pos=int(cmd["decode_pos"]),
                    )
                    resp_q.put(
                        {
                            "ok": True,
                            "data": {"rank": rank, "outputs": outs, "gpu_exec_us": exec_us},
                        }
                    )
                elif op == "inner_screen":
                    resp_q.put({"ok": True, "data": ctx.run_inner_screen_rank(cmd)})
                elif op == "apply_candidate":
                    resp_q.put({"ok": True, "data": ctx.apply_candidate_rank(cmd)})
                elif op == "rollback_last":
                    ctx.rollback_last_committed_rank(cmd["recapture_buckets"])
                    resp_q.put({"ok": True, "rank": rank})
                elif op == "sleep":
                    resp_q.put({"ok": True, "data": ctx.sleep_rank()})
                elif op == "wake":
                    resp_q.put({"ok": True, "data": ctx.wake_rank(cmd["recapture_buckets"])})
                elif op == "reattach_shm":
                    resp_q.put({"ok": True, "data": ctx.reattach_shm_rank(cmd["shm_name"])})
                elif op == "begin_profile_mode":
                    ctx.begin_profile_mode_rank(int(cmd["bucket"]))
                    resp_q.put({"ok": True, "rank": rank})
                elif op == "exec_profiled_step":
                    ctx.exec_profiled_step_rank(cmd)
                    resp_q.put({"ok": True, "rank": rank})
                elif op == "end_profile_mode":
                    resp_q.put({"ok": True, "data": ctx.end_profile_mode_rank()})
                elif op == "simulate_hang":
                    time.sleep(float(cmd.get("seconds", 5.0)))
                    resp_q.put({"ok": True, "rank": rank})
                else:
                    resp_q.put({"ok": False, "error": f"Unknown worker op `{op}`"})
            except Exception as exc:
                resp_q.put(
                    {
                        "ok": False,
                        "rank": rank,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1500:],
                    }
                )
    except BaseException as exc:
        resp_q.put(
            {
                "ok": False,
                "event": "init_failed",
                "rank": rank,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }
        )
        if ctx is not None:
            try:
                ctx.close(abort=True)
            except Exception:
                pass


def _load_reference_token_streams(worker_root: str) -> list[np.ndarray]:
    """Load real BPE prompt+greedy token streams from xengine's golden reference JSON if present."""
    if not worker_root:
        return []
    ref_path = Path(worker_root).resolve().parent / "docs/benchmarks/phase3_vllm_greedy_reference.json"
    if not ref_path.is_file():
        return []
    try:
        payload = json.loads(ref_path.read_text(encoding="utf-8"))
        cases = payload.get("cases", [])
        # Put high-confidence reasoning/factual cases first (`prime_squares_table`, `dijkstra_shortest_path`, ...)
        ordered = sorted(
            cases,
            key=lambda c: (0 if c.get("name") == "prime_squares_table" else 1, -len(c.get("prompt_token_ids", []))),
        )
        full_corpus: list[int] = []
        raw_streams: list[list[int]] = []
        for c in ordered:
            seq = [int(t) for t in c.get("prompt_token_ids", [])] + [
                int(t) for t in c.get("expected_greedy_token_ids", [])
            ]
            if seq:
                raw_streams.append(seq)
                full_corpus.extend(seq)
        if not raw_streams or not full_corpus:
            return []
        out: list[np.ndarray] = []
        for seq in raw_streams:
            extended = list(seq)
            while len(extended) < 2048:
                extended.extend(full_corpus)
            out.append(np.array(extended[:2048], dtype=np.int32))
        return out
    except Exception:
        return []


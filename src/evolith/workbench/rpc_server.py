"""JSON-Line TCP Coordinator Server (`WorkbenchGpuDaemon`) & RPC Client (`P1-3`)."""

from __future__ import annotations

import contextlib
import json
import math
import multiprocessing as mp
import os
import socketserver
import statistics
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evolith.core.cuda_slot import CudaSlotLease, cuda_init_slot
from evolith.core.hot_screen_rpc import HotScreenRpcClient
from evolith.core.surface import analyze_changeset_blast_radius, default_xengine_surface
from evolith.models import EvolutionPlane
from evolith.workbench.callsite import StepBottleneckLedger, StepOperatorSample, StepProfileReport
from evolith.workbench.native_hotswap import ExternCOpLoader, NativeOpPreflightError
from evolith.workbench.wire_shm import (
    PosixShmStepPublisher,
    WireGeometry,
    verify_wire_shm_source_parity,
)
from evolith.workbench.worker_pool import (
    WorkbenchDaemonConfig,
    _load_reference_token_streams,
    _worker_process_main,
    top2_margin_consistent_rate,
)


class WorkbenchGpuDaemon:
    """Coordinator managing `world_size` resident `StateKeeper` GPU ranks & JSON-RPC."""

    def __init__(self, cfg: WorkbenchDaemonConfig, *, shm_dir: Path | None = None) -> None:
        self.cfg = cfg.model_copy(
            update={
                "shm_name": cfg.shm_name or f"evo_wb_{os.getpid()}",
            }
        )
        self.shm_dir = shm_dir or (
            Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        )
        if self.cfg.worker_root and Path(self.cfg.worker_root).is_dir():
            verify_wire_shm_source_parity(Path(self.cfg.worker_root), strict=True)
        self._token_streams = _load_reference_token_streams(self.cfg.worker_root)
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="evolith_wb_daemon_")
        self._dist_init_file = str(Path(self._tmp_dir.name) / "dist_init")
        self._native_loader = ExternCOpLoader(Path(self._tmp_dir.name) / "native_cache")
        self._publisher = PosixShmStepPublisher(
            self.cfg.shm_name,
            WireGeometry(world_size=self.cfg.world_size),
            shm_dir=self.shm_dir,
            token_streams=self._token_streams,
        )
        self._step_counter = 0
        self._mp_ctx = mp.get_context("spawn")
        self._cmd_queues: list[Any] = []
        self._resp_queues: list[Any] = []
        self._procs: list[Any] = []
        self._started = False
        self._killed_by_watchdog = False

    def start(self) -> dict[str, Any]:
        if self._started:
            return self.status()
        t0 = time.perf_counter()
        cfg_dict = self.cfg.model_dump(mode="json")
        use_slot = self.cfg.enable_cuda_init_slot and self.cfg.runner_kind != "mock"
        slot_ctx = (
            cuda_init_slot(
                what=f"workbench:{self.cfg.runner_kind}:tp{self.cfg.world_size}",
                slot_class="workbench",
                kind="workbench",
                lock_dir=self.cfg.cuda_init_slot_dir or None,
            )
            if use_slot
            else contextlib.nullcontext(None)
        )
        slot_lease: CudaSlotLease | None = None
        with slot_ctx as lease:
            slot_lease = lease
            for r in range(self.cfg.world_size):
                cq = self._mp_ctx.Queue()
                rq = self._mp_ctx.Queue()
                proc = self._mp_ctx.Process(
                    target=_worker_process_main,
                    args=(r, cfg_dict, self._dist_init_file, str(self.shm_dir), cq, rq),
                    name=f"evolith-statekeeper-r{r}",
                    daemon=False,
                )
                proc.start()
                self._cmd_queues.append(cq)
                self._resp_queues.append(rq)
                self._procs.append(proc)

            statuses: list[dict[str, Any]] = []
            deadline = time.monotonic() + self.cfg.startup_timeout_sec
            for r, rq in enumerate(self._resp_queues):
                rem = max(0.1, deadline - time.monotonic())
                try:
                    msg = rq.get(timeout=rem)
                except Exception as exc:
                    self.force_kill_all()
                    if slot_lease is not None:
                        slot_lease.reason = "startup_timeout"
                    raise RuntimeError(
                        f"Rank {r} timed out during StateKeeper initialization after "
                        f"{self.cfg.startup_timeout_sec}s"
                    ) from exc
                if not msg.get("ok"):
                    self.force_kill_all()
                    if slot_lease is not None:
                        slot_lease.reason = "startup_failed"
                    raise RuntimeError(
                        f"Rank {r} failed startup: {msg.get('error')}\n{msg.get('traceback', '')}"
                    )
                statuses.append(msg["status"])
            if slot_lease is not None:
                slot_lease.reason = "healthy"

        self._started = True
        boot_s = round(time.perf_counter() - t0, 3)
        payload: dict[str, Any] = {"ok": True, "boot_seconds": boot_s, "ranks": statuses}
        if slot_lease is not None:
            payload["cuda_slot"] = slot_lease.record()
        return payload

    def force_kill_all(self) -> None:
        self._killed_by_watchdog = True
        for p in self._procs:
            if p.is_alive():
                p.kill()
        for p in self._procs:
            p.join(timeout=3.0)
        self._publisher.close(unlink=True)
        self._tmp_dir.cleanup()

    def _broadcast_and_collect(
        self, payload: dict[str, Any], *, timeout_sec: float | None = None
    ) -> list[dict[str, Any]]:
        if self._killed_by_watchdog:
            raise RuntimeError("Daemon worker group was terminated by watchdog")
        timeout = timeout_sec if timeout_sec is not None else self.cfg.rpc_watchdog_timeout_sec
        for cq in self._cmd_queues:
            cq.put(payload)
        return self._collect_only(timeout_sec=timeout)

    def status(self) -> dict[str, Any]:
        ranks = self._broadcast_and_collect({"op": "status"})
        total_used_mib = sum(int(r["vram"]["used_mib"]) for r in ranks)
        return {
            "ok": True,
            "world_size": self.cfg.world_size,
            "runner_kind": self.cfg.runner_kind,
            "shm_name": self.cfg.shm_name,
            "total_used_vram_mib": total_used_mib,
            "sleeping": bool(ranks[0]["sleeping"]),
            "active_version": int(ranks[0]["active_version"]),
            "scheduler_attach_epoch": int(ranks[0]["scheduler_attach_epoch"]),
            "ranks": ranks,
        }

    def _prepare_screen_plan_schedule(
        self,
        *,
        buckets: Sequence[int],
        context_len: int,
        warmup_steps: int,
        timed_steps: int,
    ) -> tuple[list[int], dict[str, list[tuple[int, int]]]]:
        max_b = max(int(b) for b in buckets)
        pages_per_seq = max(1, math.ceil((context_len + warmup_steps + timed_steps + 4) / 128))
        self._publisher.assign_linear_page_tables(
            total_seqs=max_b, pages_per_seq=pages_per_seq
        )
        # Note: PosixShmStepPublisher has 2 double-buffered slots (`step_id & 1`),
        # so in live multi-step execution we publish step-by-step OR when lockstep
        # ranks execute sequentially we coordinate per step!
        return [], {}

    def inner_screen(
        self,
        *,
        buckets: Sequence[int] | None = None,
        context_len: int = 512,
        warmup_steps: int = 4,
        timed_steps: int = 20,
        prompt_seed: int = 101,
    ) -> dict[str, Any]:
        """Run `< 5s` resident inner screen across all 8 GPUs using POSIX SHM plans."""
        t0 = time.perf_counter()
        target_buckets = [int(b) for b in (buckets or self.cfg.active_decode_buckets)]
        max_b = max(target_buckets)
        pages_per_seq = max(1, math.ceil((context_len + warmup_steps + timed_steps + 8) / 128))
        self._publisher.assign_linear_page_tables(
            total_seqs=max_b, pages_per_seq=pages_per_seq
        )
        self._broadcast_and_collect({"op": "zero_caches"})
        status_before = self.status()["ranks"]
        before_replays = int(status_before[0]["graph_telemetry"]["graph_replay_steps"])
        before_recomp = sum(int(r.get("triton_recompilations", 0)) for r in status_before)

        # Publish & execute 1-seq prefill steps matching xengine's `num_reqs=1` piecewise graphs
        seqs_per_chunk = 1
        for start_s in range(0, max_b, seqs_per_chunk):
            chunk_slots = list(range(start_s, min(max_b, start_s + seqs_per_chunk)))
            self._step_counter += 1
            self._publisher.publish_prefill_step(
                step_id=self._step_counter,
                slot_ids=chunk_slots,
                context_len=context_len,
                prompt_seed=prompt_seed,
            )
            self._step_all_ranks(
                step_id=self._step_counter,
                is_decode=False,
                bucket=0,
                num_seqs=len(chunk_slots),
                decode_pos=0,
            )

        bucket_metrics: list[dict[str, Any]] = []
        for b in target_buckets:
            for w in range(warmup_steps):
                self._step_counter += 1
                dpos = context_len + w
                self._publisher.publish_decode_step(
                    step_id=self._step_counter,
                    num_seqs=b,
                    decode_pos=dpos,
                    decode_graph_bucket=b,
                )
                self._step_all_ranks(
                    step_id=self._step_counter,
                    is_decode=True,
                    bucket=b,
                    num_seqs=b,
                    decode_pos=dpos,
                )

            st_pre = self.status()["ranks"][0]["graph_telemetry"]
            rep_start = int(st_pre["graph_replay_steps"])
            step_us_list: list[int] = []
            sample_tokens: list[int] = []
            sample_logprobs: list[float] = []
            runner_up_tokens: list[int] = []
            runner_up_logprobs: list[float] = []
            for idx in range(timed_steps):
                self._step_counter += 1
                dpos = context_len + warmup_steps + idx
                self._publisher.publish_decode_step(
                    step_id=self._step_counter,
                    num_seqs=b,
                    decode_pos=dpos,
                    decode_graph_bucket=b,
                )
                r_outs = self._step_all_ranks(
                    step_id=self._step_counter,
                    is_decode=True,
                    bucket=b,
                    num_seqs=b,
                    decode_pos=dpos,
                )
                # Use max GPU step time across ranks (true synchronized step duration)
                max_us = max(int(r["gpu_exec_us"]) for r in r_outs)
                step_us_list.append(max_us)
                if idx == 0:
                    for r in r_outs:
                        if r["outputs"]:
                            sample_tokens = [int(x[1]) for x in r["outputs"][:8]]
                            sample_logprobs = [float(x[2]) for x in r["outputs"][:8]]
                            runner_up_tokens = [int(x[3]) for x in r["outputs"][:8]]
                            runner_up_logprobs = [float(x[4]) for x in r["outputs"][:8]]
                            break

            st_post = self.status()["ranks"][0]["graph_telemetry"]
            rep_end = int(st_post["graph_replay_steps"])
            if rep_end - rep_start != timed_steps:
                raise RuntimeError(
                    f"TRACE_CUDA_GRAPH_REQUIRED: bucket={b} expected {timed_steps} "
                    f"guarded CUDAGraph replays, observed {rep_end - rep_start}"
                )

            mean_us = float(statistics.fmean(step_us_list))
            median_us = float(statistics.median(step_us_list))
            s_us = sorted(step_us_list)
            p99_us = float(s_us[min(len(s_us) - 1, max(0, math.ceil(0.99 * len(s_us)) - 1))])
            bucket_metrics.append(
                {
                    "bucket": b,
                    "steps": timed_steps,
                    "mean_step_us": round(mean_us, 2),
                    "median_step_us": round(median_us, 2),
                    "p99_step_us": round(p99_us, 2),
                    "throughput_tok_s": round((b * 1_000_000.0) / max(mean_us, 1e-6), 2),
                    "sample_tokens": sample_tokens,
                    "sample_logprobs": sample_logprobs,
                    "runner_up_tokens": runner_up_tokens,
                    "runner_up_logprobs": runner_up_logprobs,
                }
            )

        ranks_final = self.status()["ranks"]
        st_final = ranks_final[0]["graph_telemetry"]
        after_recomp = sum(int(r.get("triton_recompilations", 0)) for r in ranks_final)
        delta_recomp = max(0, after_recomp - before_recomp)
        if delta_recomp != 0:
            raise RuntimeError(
                f"TRACE_ZERO_TRITON_RECOMPILATIONS violated during inner_screen: {delta_recomp}"
            )
        geomean_tok_s = math.exp(
            statistics.fmean(math.log(max(m["throughput_tok_s"], 1e-6)) for m in bucket_metrics)
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": True,
            "elapsed_ms": elapsed_ms,
            "context_len": context_len,
            "geomean_tok_s": round(geomean_tok_s, 2),
            "eager_fallback_steps": int(st_final["eager_fallback_steps"]),
            "graph_guard_failures": int(st_final["graph_guard_failures"]),
            "graph_replay_steps": int(st_final["graph_replay_steps"]) - before_replays,
            "triton_recompilations": delta_recomp,
            "buckets": bucket_metrics,
        }

    def _collect_only(self, timeout_sec: float | None = None) -> list[dict[str, Any]]:
        timeout = timeout_sec if timeout_sec is not None else self.cfg.rpc_watchdog_timeout_sec
        deadline = time.monotonic() + timeout
        out: list[dict[str, Any]] = []
        first_error: str | None = None
        for r, rq in enumerate(self._resp_queues):
            rem = max(0.02, deadline - time.monotonic())
            try:
                msg = rq.get(timeout=rem)
            except Exception as exc:
                self.force_kill_all()
                raise TimeoutError(
                    f"Hard multi-rank watchdog tripped on rank {r} after {timeout}s; "
                    "SIGKILLed worker group cleanly"
                ) from exc
            if not msg.get("ok"):
                if first_error is None:
                    first_error = f"Rank {r} error: {msg.get('error')}"
            else:
                out.append(msg.get("data", msg))
        if first_error is not None:
            raise RuntimeError(first_error)
        return out

    def _step_all_ranks(
        self,
        *,
        step_id: int,
        is_decode: bool,
        bucket: int,
        num_seqs: int,
        decode_pos: int,
    ) -> list[dict[str, Any]]:
        return self._broadcast_and_collect(
            {
                "op": "exec_step",
                "step_id": step_id,
                "is_decode": is_decode,
                "bucket": bucket,
                "num_seqs": num_seqs,
                "decode_pos": decode_pos,
            }
        )

    def hot_apply(
        self,
        *,
        candidate_id: str = "wb-cand",
        changed_files: Sequence[str] = (),
        changed_config_keys: Sequence[str] = (),
        patch_text: str = "",
        hook_code: str = "",
        native_op: dict[str, Any] | None = None,
        recapture_buckets: Sequence[int] | None = None,
        refit_weights: bool = False,
        shadow_check: bool = True,
        shadow_bucket: int = 16,
        shadow_logprob_atol: float = 2.0,
        shadow_min_token_match: float = 0.875,
        watchdog_timeout_sec: float = 20.0,
    ) -> dict[str, Any]:
        """2PC transactional `hot_apply` across all 8 resident GPU ranks + `--shadow` check.

        When `native_op` is provided (`cuda_source` or `c_source`), compiles ONCE into a
        content-addressed `libevo_<op>_<sha12>.so` and runs mandatory out-of-process
        preflight BEFORE touching any of the 8 resident 475 GiB `StateKeeper` ranks.
        """
        t0 = time.perf_counter()
        target_buckets = [int(b) for b in (recapture_buckets or self.cfg.active_decode_buckets)]
        probe_b = shadow_bucket if shadow_bucket in target_buckets else target_buckets[0]

        compiled_native_payload: dict[str, Any] | None = None
        native_compile_ms = 0.0
        native_preflight_ms = 0.0
        if native_op is not None:
            op_name = str(native_op["op_name"])
            symbol_name = str(native_op["symbol_name"])
            smoke_expr = str(native_op.get("smoke_expr", ""))
            preflight_timeout = float(native_op.get("preflight_timeout_sec", 15.0))
            try:
                tc0 = time.perf_counter()
                if "cuda_source" in native_op and native_op["cuda_source"]:
                    extra_nvcc = tuple(str(f) for f in native_op.get("extra_flags", ("-O3",)))
                    comp = self._native_loader.compile_cuda_source(
                        op_name,
                        str(native_op["cuda_source"]),
                        symbol_name=symbol_name,
                        arch=native_op.get("arch"),
                        extra_nvcc_flags=extra_nvcc,
                    )
                    cuda_dev = str(native_op.get("preflight_cuda_device", "0"))
                elif "c_source" in native_op and native_op["c_source"]:
                    extra_c = tuple(str(f) for f in native_op.get("extra_flags", ("-O2",)))
                    comp = self._native_loader.compile_c_source(
                        op_name,
                        str(native_op["c_source"]),
                        symbol_name=symbol_name,
                        extra_cflags=extra_c,
                    )
                    cuda_dev = None
                else:
                    raise NativeOpPreflightError(
                        "`native_op` must supply non-empty `cuda_source` or `c_source`"
                    )
                native_compile_ms = round((time.perf_counter() - tc0) * 1000.0, 2)

                tp0 = time.perf_counter()
                self._native_loader.preflight_in_subprocess(
                    comp,
                    smoke_expr=smoke_expr,
                    timeout_sec=preflight_timeout,
                    cuda_device=cuda_dev,
                )
                native_preflight_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
                compiled_native_payload = {
                    "op_name": comp.op_name,
                    "symbol_name": comp.symbol_name,
                    "content_hash": comp.content_hash,
                    "so_path": str(comp.so_path),
                    "backend": comp.backend,
                    "argtypes": list(native_op.get("argtypes", ())),
                    "restype": native_op.get("restype", "i32"),
                }
            except NativeOpPreflightError as exc:
                return {
                    "ok": False,
                    "committed": False,
                    "rolled_back": False,
                    "failure_kind": "native_preflight_rejected",
                    "failure_detail": str(exc),
                    "native_compile_ms": native_compile_ms,
                    "native_preflight_ms": native_preflight_ms,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        inc_tokens: list[int] = []
        inc_lps: list[float] = []
        inc_ru_tokens: list[int] = []
        inc_ru_lps: list[float] = []
        if shadow_check:
            self._broadcast_and_collect({"op": "zero_caches"})
            inc_probe = self.inner_screen(
                buckets=[probe_b], context_len=512, warmup_steps=4, timed_steps=1, prompt_seed=777
            )
            b0 = inc_probe["buckets"][0]
            inc_tokens = b0["sample_tokens"]
            inc_lps = b0["sample_logprobs"]
            inc_ru_tokens = b0.get("runner_up_tokens", [])
            inc_ru_lps = b0.get("runner_up_logprobs", [])

        try:
            rank_results = self._broadcast_and_collect(
                {
                    "op": "apply_candidate",
                    "candidate_id": candidate_id,
                    "changed_files": list(changed_files),
                    "changed_config_keys": list(changed_config_keys),
                    "patch_text": patch_text,
                    "hook_code": hook_code,
                    "compiled_native_op": compiled_native_payload,
                    "recapture_buckets": target_buckets,
                    "refit_weights": refit_weights,
                    "watchdog_timeout_sec": watchdog_timeout_sec,
                },
                timeout_sec=watchdog_timeout_sec + 10.0,
            )
        except TimeoutError as exc:
            return {
                "ok": False,
                "committed": False,
                "rolled_back": False,
                "killed_worker_group": True,
                "failure_kind": "timeout_watchdog",
                "failure_detail": str(exc),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        r0 = rank_results[0]
        if not r0.get("committed"):
            return {
                "ok": False,
                **r0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if shadow_check and inc_tokens:
            self._broadcast_and_collect({"op": "zero_caches"})
            cand_probe = self.inner_screen(
                buckets=[probe_b], context_len=512, warmup_steps=4, timed_steps=1, prompt_seed=777
            )
            cb0 = cand_probe["buckets"][0]
            cand_tokens = cb0["sample_tokens"]
            cand_lps = cb0["sample_logprobs"]
            cand_ru_tokens = cb0.get("runner_up_tokens", [])
            cand_ru_lps = cb0.get("runner_up_logprobs", [])
            outlier_atol = max(6.0, shadow_logprob_atol * 3.0)
            matches = top2_margin_consistent_rate(
                inc_tokens,
                inc_lps,
                inc_ru_tokens,
                inc_ru_lps,
                cand_tokens,
                cand_lps,
                cand_ru_tokens,
                cand_ru_lps,
                logprob_atol=outlier_atol,
            )
            lp_diffs = [abs(a - b) for a, b in zip(inc_lps, cand_lps, strict=True)]
            median_lp_diff = float(statistics.median(lp_diffs)) if lp_diffs else 0.0
            max_lp_diff = max(lp_diffs, default=0.0)
            if (
                matches < shadow_min_token_match
                or median_lp_diff > shadow_logprob_atol
                or max_lp_diff > outlier_atol
            ):
                self._broadcast_and_collect(
                    {"op": "rollback_last", "recapture_buckets": target_buckets}
                )
                return {
                    "ok": False,
                    "committed": False,
                    "rolled_back": True,
                    "active_version": r0["active_version"],
                    "failure_kind": "shadow_drift",
                    "failure_detail": (
                        f"Shadow differential check failed vs incumbent on bucket={probe_b}: "
                        f"token_match_rate={matches:.2%} (min={shadow_min_token_match:.2%}), "
                        f"median_logprob_diff={median_lp_diff:.4f} (max={shadow_logprob_atol:.4f}), "
                        f"max_logprob_diff={max_lp_diff:.4f} (max={outlier_atol:.4f})"
                    ),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        return {
            "ok": True,
            **r0,
            "native_so_path": compiled_native_payload["so_path"] if compiled_native_payload else "",
            "native_content_hash": compiled_native_payload["content_hash"] if compiled_native_payload else "",
            "native_compile_ms": native_compile_ms,
            "native_preflight_ms": native_preflight_ms,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def sleep(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        ranks = self._broadcast_and_collect({"op": "sleep"})
        total_freed = sum(int(r["freed_vram_mib"]) for r in ranks)
        return {
            "ok": True,
            "sleeping": True,
            "freed_vram_mib_total": total_freed,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ranks": ranks,
        }

    def wake(self, *, recapture_buckets: Sequence[int] | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        target_buckets = [int(b) for b in (recapture_buckets or self.cfg.active_decode_buckets)]
        ranks = self._broadcast_and_collect(
            {"op": "wake", "recapture_buckets": target_buckets}
        )
        total_restored = sum(int(r["restored_vram_mib"]) for r in ranks)
        return {
            "ok": True,
            "sleeping": False,
            "restored_vram_mib_total": total_restored,
            "kv_generation": int(ranks[0]["kv_generation"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "ranks": ranks,
        }

    def reattach_shm(self, new_shm_name: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        new_pub = PosixShmStepPublisher(
            new_shm_name,
            WireGeometry(world_size=self.cfg.world_size),
            shm_dir=self.shm_dir,
            token_streams=self._token_streams,
        )
        old_pub = self._publisher
        self._publisher = new_pub
        self.cfg = self.cfg.model_copy(update={"shm_name": new_shm_name})
        ranks = self._broadcast_and_collect(
            {"op": "reattach_shm", "shm_name": new_shm_name}
        )
        old_pub.close(unlink=True)
        return {
            "ok": True,
            "shm_name": new_shm_name,
            "scheduler_attach_epoch": int(ranks[0]["scheduler_attach_epoch"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def profile_step(
        self,
        *,
        bucket: int = 32,
        context_len: int = 512,
        warmup_steps: int = 3,
        timed_steps: int = 8,
        top_k_contracts: int = 4,
        blocked_niches: Sequence[str] = (),
        prompt_seed: int = 101,
    ) -> dict[str, Any]:
        """Measure resident step bottlenecks via CUDA Events & export `CallSiteContract`s.

        1. Measures ground-truth captured `CUDAGraph` step latency on `bucket`.
        2. Runs lockstep CUDA Event stage attribution across all `world_size` ranks
           using 1-step-at-a-time SHM parity publication (`step_id & 1` safe), then
           cleanly restores the resident `GuardedCudaGraphProxy` without recapture.
        3. Feeds measured non-overlapping stage shares + explicit `unattributed_step_us`
           into `StepBottleneckLedger` and extracts frozen `CallSiteContract`s.
        """
        t0 = time.perf_counter()
        target_b = int(bucket)
        if target_b not in self.cfg.active_decode_buckets:
            target_b = int(self.cfg.active_decode_buckets[-1])

        graph_scr = self.inner_screen(
            buckets=[target_b],
            context_len=context_len,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            prompt_seed=prompt_seed,
        )
        captured_graph_step_us = float(graph_scr["buckets"][0]["median_step_us"])

        pages_per_seq = max(1, math.ceil((context_len + warmup_steps + timed_steps + 8) / 128))
        self._publisher.assign_linear_page_tables(
            total_seqs=target_b, pages_per_seq=pages_per_seq
        )
        self._broadcast_and_collect({"op": "zero_caches"})
        self._broadcast_and_collect({"op": "begin_profile_mode", "bucket": target_b})
        rank_profiles: list[dict[str, Any]] = []
        try:
            for s_idx in range(target_b):
                self._step_counter += 1
                self._publisher.publish_prefill_step(
                    step_id=self._step_counter,
                    slot_ids=[s_idx],
                    context_len=context_len,
                    prompt_seed=prompt_seed,
                )
                self._step_all_ranks(
                    step_id=self._step_counter,
                    is_decode=False,
                    bucket=0,
                    num_seqs=1,
                    decode_pos=0,
                )

            total_iters = warmup_steps + timed_steps
            for i in range(total_iters):
                self._step_counter += 1
                dpos = context_len + i
                self._publisher.publish_decode_step(
                    step_id=self._step_counter,
                    num_seqs=target_b,
                    decode_pos=dpos,
                    decode_graph_bucket=target_b,
                )
                self._broadcast_and_collect(
                    {
                        "op": "exec_profiled_step",
                        "step_id": self._step_counter,
                        "bucket": target_b,
                        "num_seqs": target_b,
                        "decode_pos": dpos,
                        "record_events": i >= warmup_steps,
                    }
                )
        finally:
            rank_profiles = self._broadcast_and_collect({"op": "end_profile_mode"})

        surface = default_xengine_surface()
        unit_by_id = {u.unit_id: u for u in surface.units}
        stage_unit_map: dict[str, tuple[str, str]] = {
            "dsv4.b12x_moe_ffn": (
                "kernels.b12x_sm120",
                "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
            ),
            "dsv4.mla_dsa_attn": (
                "kernels.b12x_sm120",
                "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
            ),
            "dsv4.mhc_allreduce": (
                "kernels.shm_allreduce_csrc",
                "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu",
            ),
            "dsv4.shm_top2_argmax": (
                "kernels.shm_allreduce_csrc",
                "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu",
            ),
            "dsv4.lm_head_logits": (
                "models.runner",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
            "dsv4.engram_lookup": (
                "models.runner",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
            "dsv4.attn_meta_prep": (
                "models.runner",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
        }

        all_stage_keys: list[str] = sorted(
            {sk for rp in rank_profiles for sk in rp.get("stages", {})}
        )
        rank_whole_list = [float(rp["instrumented_step_us"]) for rp in rank_profiles]
        mean_whole_us = round(float(statistics.fmean(rank_whole_list)), 2)
        max_rank_us = round(max(rank_whole_list, default=0.0), 2)

        samples: list[StepOperatorSample] = []
        attributed_us = 0.0
        for sk in all_stage_keys:
            vals = [float(rp["stages"].get(sk, {}).get("step_us", 0.0)) for rp in rank_profiles]
            mean_stage_us = round(float(statistics.fmean(vals)), 2)
            attributed_us += mean_stage_us
            r0_meta: dict[str, Any] = next(
                (rp["stages"][sk] for rp in rank_profiles if sk in rp.get("stages", {})),
                {},
            )
            uid, rep_file = stage_unit_map.get(
                sk, ("models.runner", "worker/xengine_worker/models/deepseek_v41_sm120.py")
            )
            blast = analyze_changeset_blast_radius(surface, changed_files=(rep_file,))
            udecl = unit_by_id.get(uid)
            shapes_t = tuple(tuple(int(d) for d in shp) for shp in r0_meta.get("shapes", ()))
            strides_t = tuple(tuple(int(d) for d in st) for st in r0_meta.get("strides", ()))
            samples.append(
                StepOperatorSample(
                    op_name=sk,
                    plane=EvolutionPlane.L1_KERNEL,
                    calls_per_step=int(r0_meta.get("calls", 1)),
                    total_step_us=mean_stage_us,
                    supported=blast.can_hot_apply_in_workbench,
                    niche_key=f"(plane={EvolutionPlane.L1_KERNEL.value},op={sk})",
                    unit_id=uid,
                    action_rung=blast.rung_name,
                    hotswap_extern_c=bool(udecl.hotswap_extern_c) if udecl else False,
                    shapes=shapes_t,
                    strides=strides_t,
                    dtype=str(r0_meta.get("dtype", "bfloat16")),
                )
            )

        effective_whole_us = max(mean_whole_us, round(attributed_us, 2))
        unattributed_us = round(max(0.0, effective_whole_us - attributed_us), 2)
        if unattributed_us > 0.0:
            samples.append(
                StepOperatorSample(
                    op_name="step.unattributed_glue",
                    plane=EvolutionPlane.L1_KERNEL,
                    calls_per_step=1,
                    total_step_us=unattributed_us,
                    supported=False,
                    niche_key="(plane=l1_kernel,op=step.unattributed_glue)",
                    boundary_note=(
                        "Inter-stage stream glue, embedding, and final RMSNorm outside "
                        "instrumented module hooks (tracked explicitly as observation gap)"
                    ),
                )
            )

        blocked_set = set(str(x) for x in blocked_niches)
        ledger = StepBottleneckLedger(samples)
        supported_ranked, capability_gaps = ledger.rank_targets(blocked_niches=blocked_set)
        contracts = ledger.build_callsite_contracts(
            bucket=target_b,
            world_size=self.cfg.world_size,
            top_k=top_k_contracts,
            blocked_niches=blocked_set,
        )
        cov = (attributed_us / effective_whole_us) if effective_whole_us > 0.0 else 0.0
        report = StepProfileReport(
            ok=True,
            bucket=target_b,
            context_len=context_len,
            warmup_steps=warmup_steps,
            timed_steps=timed_steps,
            world_size=self.cfg.world_size,
            captured_graph_step_us=round(captured_graph_step_us, 2),
            instrumented_gpu_step_us=round(effective_whole_us, 2),
            max_rank_step_us=max_rank_us,
            attributed_stage_us=round(attributed_us, 2),
            unattributed_step_us=unattributed_us,
            coverage_fraction=round(min(1.0, max(0.0, cov)), 4),
            samples=samples,
            supported_ranked=supported_ranked,
            capability_gaps=capability_gaps,
            selected_target=supported_ranked[0] if supported_ranked else None,
            callsite_contracts=contracts,
            blocked_niches_excluded=sorted(blocked_set),
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return report.model_dump(mode="json")

    def shutdown(self) -> dict[str, Any]:
        if not self._started or self._killed_by_watchdog:
            self._publisher.close(unlink=True)
            self._tmp_dir.cleanup()
            return {"ok": True}
        try:
            for cq in self._cmd_queues:
                cq.put({"op": "shutdown"})
            for rq in self._resp_queues:
                rq.get(timeout=15.0)
            for p in self._procs:
                p.join(timeout=10.0)
        finally:
            self.force_kill_all()
        return {"ok": True}

    def dispatch_rpc(self, request: dict[str, Any]) -> dict[str, Any]:
        method = str(request.get("method", ""))
        params = dict(request.get("params") or {})
        if method == "ping":
            return {"ok": True, "pong": True, "shm_name": self.cfg.shm_name}
        if method == "status":
            return self.status()
        if method == "inner_screen":
            return self.inner_screen(**params)
        if method == "profile_step":
            return self.profile_step(**params)
        if method == "hot_apply":
            return self.hot_apply(**params)
        if method == "sleep":
            return self.sleep()
        if method == "wake":
            return self.wake(**params)
        if method == "reattach_shm":
            return self.reattach_shm(**params)
        if method == "simulate_hang":
            self._broadcast_and_collect(
                {"op": "simulate_hang", "seconds": float(params.get("seconds", 5.0))},
                timeout_sec=float(params.get("watchdog_timeout_sec", 0.2)),
            )
            return {"ok": True}
        if method == "shutdown":
            return self.shutdown()
        return {"ok": False, "error": f"Unknown RPC method `{method}`"}

    def serve_forever(self) -> None:
        self.start()
        daemon_ref = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw = self.rfile.readline()
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8"))
                    method = req.get("method")
                    resp = daemon_ref.dispatch_rpc(req)
                except Exception as exc:
                    method = None
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                self.wfile.flush()
                if method == "shutdown":
                    self.server.shutdown()

        class _ThreadedServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
            allow_reuse_address = True
            daemon_threads = True

        with _ThreadedServer((self.cfg.host, self.cfg.port), _Handler) as srv:
            self.cfg = self.cfg.model_copy(update={"port": int(srv.server_address[1])})
            srv.serve_forever()


class WorkbenchRpcClient(HotScreenRpcClient):
    """Lightweight JSON-line TCP client for `WorkbenchGpuDaemon`."""

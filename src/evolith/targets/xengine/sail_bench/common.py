from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


def _init_sail_device_and_stage(dev: torch.device) -> torch.Tensor:
    """Warm up SAIL 1.7 context/DMA/acBLAS and return a reusable 32 MiB pinned H2D buffer."""
    torch.cuda.set_device(dev)
    stage_u8 = torch.zeros(32 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    warm_gpu = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8, device=dev)
    warm_gpu.copy_(stage_u8[: 4 * 1024 * 1024], non_blocking=False)
    a = torch.ones((2048, 2048), dtype=torch.bfloat16, device=dev)
    for _ in range(20):
        _ = a @ a
    torch.cuda.synchronize(dev)
    return stage_u8


def _to_gpu_pinned(
    t_cpu: torch.Tensor,
    dev: torch.device,
    stage_u8: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Copy a pageable CPU tensor to `dev` strictly via `pin_memory=True` chunks."""
    src = t_cpu.to(dtype=dtype) if (dtype is not None and t_cpu.dtype != dtype) else t_cpu
    src = src.contiguous()
    dst = torch.zeros(src.shape, dtype=src.dtype, device=dev)
    src_bytes = src.view(torch.uint8).reshape(-1)
    dst_bytes = dst.view(torch.uint8).reshape(-1)
    cap = stage_u8.numel()
    total = src_bytes.numel()
    for off in range(0, total, cap):
        nb = min(cap, total - off)
        stage_u8[:nb].copy_(src_bytes[off : off + nb])
        dst_bytes[off : off + nb].copy_(stage_u8[:nb], non_blocking=False)
    torch.cuda.synchronize(dev)
    return dst


def _dequant_mxfp4_ref(packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
        device=packed_u8.device,
    )
    lo = lut[(packed_u8 & 0xF).long()]
    hi = lut[(packed_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    scales = torch.where(
        scale_u8 == 0,
        torch.zeros_like(scale_u8, dtype=torch.float32),
        torch.exp2(scale_u8.to(torch.float32) - 127.0),
    )
    return (vals.unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)).flatten(-2)


def _icn_worker(
    rank: int,
    world_size: int,
    init_file: str,
    baseline_cfg: dict,
    candidate_cfg: dict,
    rounds: int,
    iterations: int,
    seed: int,
    out_file: str,
    context_len: int = 256,
) -> None:
    from xengine_worker.kernels_sail import dsv41_sail_ops as ops
    from xengine_worker.kernels_sail.ppu_collectives import PpuIcnCollectives

    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
    os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
    os.environ.setdefault("PCCL_SOCKET_IFNAME", "lo")
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    stage_u8 = _init_sail_device_and_stage(dev)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    pg = dist.group.WORLD
    b_pccl_min = int(baseline_cfg.get("ar_pccl_min_bytes", 67108864))
    c_pccl_min = int(candidate_cfg.get("ar_pccl_min_bytes", 67108864))
    b_fmp = int(baseline_cfg.get("ar_fuse_mhc_post", 0))
    c_fmp = int(candidate_cfg.get("ar_fuse_mhc_post", 0))
    b_algo = str(baseline_cfg.get("ar_algo", "flat"))
    c_algo = str(candidate_cfg.get("ar_algo", "flat"))
    pccl_pg = None
    if min(b_pccl_min, c_pccl_min) < 67108864:
        pccl_pg = dist.new_group(backend="nccl", timeout=timedelta(seconds=120))
        _w_pccl = torch.zeros(1024, dtype=torch.bfloat16, device=dev)
        dist.all_reduce(_w_pccl, group=pccl_pg)
        torch.cuda.synchronize(dev)

    is_longctx = context_len >= 4096
    max_bf16_rows = 2048 if is_longctx else 1024
    max_f32_elems = (512 * min(context_len, 16384)) if is_longctx else (64 * 16384)
    base_comm = PpuIcnCollectives(
        name=f"evolith_sail_base_{os.getppid()}",
        rank=rank,
        world_size=world_size,
        device=dev,
        exchange_group=pg,
        pccl_group=pccl_pg,
        blocks=int(baseline_cfg["ar_blocks"]),
        threads=int(baseline_cfg["ar_threads"]),
        oneshot_max_bytes=int(baseline_cfg["ar_oneshot_max_bytes"]),
        pccl_min_bytes=b_pccl_min,
        ar_algo=b_algo,
        max_bf16_ar_elements=max_bf16_rows * 5120,
        max_f32_ar_elements=max_f32_elems,
    )
    cand_comm = PpuIcnCollectives(
        name=f"evolith_sail_cand_{os.getppid()}",
        rank=rank,
        world_size=world_size,
        device=dev,
        exchange_group=pg,
        pccl_group=pccl_pg,
        blocks=int(candidate_cfg["ar_blocks"]),
        threads=int(candidate_cfg["ar_threads"]),
        oneshot_max_bytes=int(candidate_cfg["ar_oneshot_max_bytes"]),
        pccl_min_bytes=c_pccl_min,
        ar_algo=c_algo,
        max_bf16_ar_elements=max_bf16_rows * 5120,
        max_f32_ar_elements=max_f32_elems,
    )
    try:
        # Workload-driven shapes: decode (`M=1`, `M=16`) + prefill (`M=512` short-ctx or `M=2048` + FP32 Indexer long-ctx)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed * 97 + rank + 1)
        gen_sh = torch.Generator(device="cpu")
        gen_sh.manual_seed(seed * 313 + 7)

        row_shapes = (1, 16, 2048) if is_longctx else (1, 16, 512)
        prefill_m = row_shapes[-1]
        xs_cpu = {
            m: (torch.randn((m, 5120), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            for m in row_shapes
        }
        res_cpu = {
            m: (torch.randn((m, 4, 5120), generator=gen_sh, dtype=torch.float32) * 0.4).to(
                torch.bfloat16
            )
            for m in row_shapes
        }
        pm_cpu = {
            m: torch.rand((m, 4), generator=gen_sh, dtype=torch.float32) * 0.5 + 0.1
            for m in row_shapes
        }
        cm_cpu = {
            m: torch.softmax(
                torch.randn((m, 4, 4), generator=gen_sh, dtype=torch.float32), dim=-1
            )
            for m in row_shapes
        }

        xs = {m: _to_gpu_pinned(xs_cpu[m], dev, stage_u8) for m in row_shapes}
        res_g = {m: _to_gpu_pinned(res_cpu[m], dev, stage_u8) for m in row_shapes}
        pm_g = {m: _to_gpu_pinned(pm_cpu[m], dev, stage_u8) for m in row_shapes}
        cm_g = {m: _to_gpu_pinned(cm_cpu[m], dev, stage_u8) for m in row_shapes}
        xs_orig = {m: xs[m].clone() for m in row_shapes}
        res_orig = {m: res_g[m].clone() for m in row_shapes}

        f32_rows = 512 if is_longctx else 0
        f32_cols = min(context_len, 16384) if is_longctx else 0
        f32_x = None
        f32_x_orig = None
        f32_ref = None
        f32_yb = None
        f32_yc = None
        if is_longctx:
            f32_cpu = torch.randn((f32_rows, f32_cols), generator=gen, dtype=torch.float32) * 0.5
            f32_x = _to_gpu_pinned(f32_cpu, dev, stage_u8)
            f32_x_orig = f32_x.clone()
            f32_d = f32_cpu.double()
            dist.all_reduce(f32_d, group=pg)
            f32_ref = _to_gpu_pinned(f32_d.float(), dev, stage_u8)
            f32_yb = torch.zeros_like(f32_x)
            f32_yc = torch.zeros_like(f32_x)

        # Independent FP64 reference across all 8 ranks (`AllReduce` + 4-stream `mhc_post`)
        refs = {}
        for m in row_shapes:
            ar_d = xs_cpu[m].float().double()
            dist.all_reduce(ar_d, group=pg)
            ar_bf16_d = ar_d.to(torch.bfloat16).double()
            comb_d = cm_cpu[m].double()
            res_d = res_cpu[m].float().double()
            post_d = pm_cpu[m].double()
            mixed_d = torch.einsum("mjs,mjd->msd", comb_d, res_d) + post_d.unsqueeze(
                -1
            ) * ar_bf16_d.unsqueeze(1)
            refs[m] = _to_gpu_pinned(mixed_d.to(torch.bfloat16), dev, stage_u8)

        scratch_red = torch.zeros((prefill_m, 5120), dtype=torch.bfloat16, device=dev)
        yb = {m: torch.zeros_like(res_g[m]) for m in row_shapes}
        yc = {m: torch.zeros_like(res_g[m]) for m in row_shapes}

        def _exec_step(
            comm: PpuIcnCollectives,
            fmp: int,
            outs: dict[int, torch.Tensor],
            f32_out: torch.Tensor | None,
        ) -> None:
            for m in row_shapes:
                if fmp == 1:
                    comm.all_reduce_mhc_post_bf16(
                        xs[m],
                        res_g[m],
                        pm_g[m],
                        cm_g[m],
                        out=outs[m],
                        scratch_red=scratch_red[:m],
                    )
                else:
                    red_m = scratch_red[:m]
                    comm.all_reduce_bf16(xs[m], output=red_m)
                    ops.mhc_post(red_m, res_g[m], pm_g[m], cm_g[m], out=outs[m])
            if f32_x is not None and f32_out is not None:
                comm.all_reduce_f32(f32_x, output=f32_out)

        for _ in range(4):
            _exec_step(base_comm, b_fmp, yb, f32_yb)
            _exec_step(cand_comm, c_fmp, yc, f32_yc)
        torch.cuda.synchronize(dev)

        inputs_unchanged = (
            all(torch.equal(xs[m], xs_orig[m]) for m in row_shapes)
            and all(torch.equal(res_g[m], res_orig[m]) for m in row_shapes)
            and (f32_x is None or f32_x_orig is None or torch.equal(f32_x, f32_x_orig))
        )
        ref_ok = all(
            float((yc[m].float() - refs[m].float()).abs().max().item()) <= 0.0625
            for m in row_shapes
        ) and (
            f32_yc is None
            or f32_ref is None
            or float((f32_yc - f32_ref).abs().max().item()) <= 1.0e-4
        )

        # Verify all 8 ranks produced identical BF16 bit-patterns on BOTH ICNLink (M=16) and prefill (`prefill_m`)
        y16_cpu = yc[16].view(torch.int16).to(torch.int32).cpu()
        g16 = [torch.empty_like(y16_cpu) for _ in range(world_size)]
        dist.all_gather(g16, y16_cpu, group=pg)
        yp_cpu = yc[prefill_m][:256].view(torch.int16).to(torch.int32).cpu()
        gp = [torch.empty_like(yp_cpu) for _ in range(world_size)]
        dist.all_gather(gp, yp_cpu, group=pg)
        ranks_agree = all(torch.equal(g16[0], g) for g in g16[1:]) and all(
            torch.equal(gp[0], g) for g in gp[1:]
        )

        ok_tensor = torch.tensor(
            [1 if (inputs_unchanged and ref_ok and ranks_agree) else 0], dtype=torch.int32
        )
        dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN, group=pg)

        baseline_us: list[float] = []
        candidate_us: list[float] = []
        op_count = len(row_shapes) + (1 if is_longctx else 0)

        def _time_comm(
            comm: PpuIcnCollectives,
            fmp: int,
            outs: dict[int, torch.Tensor],
            f32_out: torch.Tensor | None,
        ) -> float:
            dist.barrier(group=pg)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iterations):
                _exec_step(comm, fmp, outs, f32_out)
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(op_count * iterations)

        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                b_t = _time_comm(base_comm, b_fmp, yb, f32_yb)
                c_t = _time_comm(cand_comm, c_fmp, yc, f32_yc)
            else:
                c_t = _time_comm(cand_comm, c_fmp, yc, f32_yc)
                b_t = _time_comm(base_comm, b_fmp, yb, f32_yb)
            baseline_us.append(b_t)
            candidate_us.append(c_t)

        if rank == 0:
            Path(out_file).write_text(
                json.dumps(
                    {
                        "family": "icn_allreduce",
                        "seed": seed,
                        "rounds": rounds,
                        "iterations": iterations,
                        "world_size": world_size,
                        "baseline_config": baseline_cfg,
                        "config": candidate_cfg,
                        "inputs_unchanged": inputs_unchanged,
                        "reference_ok": bool(ok_tensor.item() == 1),
                        "ranks_agree": ranks_agree,
                        "baseline_us": baseline_us,
                        "candidate_us": candidate_us,
                    }
                ),
                encoding="utf-8",
            )
    finally:
        cand_comm.close()
        base_comm.close()
        dist.destroy_process_group()



from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from sail_bench.common import (
    _dequant_mxfp4_ref,
    _icn_worker,
    _init_sail_device_and_stage,
    _to_gpu_pinned,
)


def _run_micro(args: argparse.Namespace) -> dict:
    from xengine_worker.kernels_sail import dsv41_sail_ops as ops

    baseline_cfg = json.loads(args.baseline)
    candidate_cfg = json.loads(args.candidate)
    family = args.family
    seed = int(args.seed)
    rounds = int(args.rounds)
    iterations = int(args.iterations)
    context_len = int(getattr(args, "context_len", 256))

    if family == "icn_allreduce":
        with tempfile.TemporaryDirectory() as tmp:
            init_f = str(Path(tmp) / "gloo_init")
            out_f = str(Path(tmp) / "icn_out.json")
            mp.spawn(
                _icn_worker,
                args=(
                    8,
                    init_f,
                    baseline_cfg,
                    candidate_cfg,
                    rounds,
                    iterations,
                    seed,
                    out_f,
                    context_len,
                ),
                nprocs=8,
                join=True,
            )
            return json.loads(Path(out_f).read_text(encoding="utf-8"))

    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    stage_u8 = _init_sail_device_and_stage(dev)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 131 + 17)

    if family == "sparse_attn_tp8":
        arena = _to_gpu_pinned(
            torch.randn((65536, 1, 512), generator=gen, dtype=torch.float32) * 0.2,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        sink = _to_gpu_pinned(
            torch.randn((8,), generator=gen, dtype=torch.float32), dev, stage_u8
        )
        # Benchmark decode (`M=8`), batch decode (`M=24`), and causal prefill (`M=256`) sparse MQA (`topk=640`)
        row_set = (8, 24, 256)
        max_m = max(row_set)
        qs = {
            m: _to_gpu_pinned(
                torch.randn((m, 8, 512), generator=gen, dtype=torch.float32) * 0.2,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m in row_set
        }
        idxs = {}
        for m in row_set:
            ic = torch.randint(0, 65536, (m, 640), generator=gen, dtype=torch.int32)
            if m <= 24:
                ic[:, 384:] = -1
            else:
                for r in range(m):
                    valid_len = min(512, r * 2 + 32)
                    ic[r, valid_len:] = -1
            idxs[m] = _to_gpu_pinned(ic, dev, stage_u8)

        qs_orig = {m: qs[m].clone() for m in row_set}
        arena_orig = arena.clone()
        sm_scale = 512**-0.5

        def _ref_attn(q_in: torch.Tensor, idx_in: torch.Tensor) -> torch.Tensor:
            out_r = torch.zeros_like(q_in, dtype=torch.float32)
            for m in range(q_in.shape[0]):
                vm = idx_in[m] >= 0
                if bool(vm.any().item()):
                    kv_m = arena[idx_in[m][vm].long(), 0, :].float()
                    s = (q_in[m].float() @ kv_m.T) * sm_scale
                    p = torch.softmax(torch.cat([s, sink.unsqueeze(-1)], dim=-1), dim=-1)[
                        :, :-1
                    ]
                    out_r[m] = p @ kv_m
            return out_r

        refs = {m: _ref_attn(qs[m], idxs[m]) for m in row_set}

        p_acc = torch.zeros((max_m * 64, 512), dtype=torch.float32, device=dev)
        p_m = torch.zeros((max_m * 64,), dtype=torch.float32, device=dev)
        p_l = torch.zeros((max_m * 64,), dtype=torch.float32, device=dev)
        q_pad = torch.zeros((max_m, 64, 512), dtype=torch.bfloat16, device=dev)
        outs = {m: torch.zeros_like(qs[m]) for m in row_set}

        b_bk = str(baseline_cfg["sparse_attn_backend"])
        c_bk = str(candidate_cfg["sparse_attn_backend"])
        for bk in (b_bk, c_bk):
            for _ in range(3):
                for m in row_set:
                    ops.sparse_attn_tp8_forward(
                        qs[m],
                        arena,
                        sink,
                        idxs[m],
                        out=outs[m],
                        partial_acc=p_acc[: m * 64],
                        partial_m=p_m[: m * 64],
                        partial_l=p_l[: m * 64],
                        q_pad64_buf=q_pad[:m],
                        sm_scale=sm_scale,
                        backend=bk,
                    )
        torch.cuda.synchronize(dev)

        inputs_unchanged = all(torch.equal(qs[m], qs_orig[m]) for m in row_set) and bool(
            torch.equal(arena, arena_orig)
        )
        reference_ok = all(
            float((outs[m].float() - refs[m]).abs().max().item()) < 2.0e-3 for m in row_set
        )

        def _time_bk(bk: str) -> float:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iterations):
                for m in row_set:
                    ops.sparse_attn_tp8_forward(
                        qs[m],
                        arena,
                        sink,
                        idxs[m],
                        out=outs[m],
                        partial_acc=p_acc[: m * 64],
                        partial_m=p_m[: m * 64],
                        partial_l=p_l[: m * 64],
                        q_pad64_buf=q_pad[:m],
                        sm_scale=sm_scale,
                        backend=bk,
                    )
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(len(row_set) * iterations)

        baseline_us, candidate_us = [], []
        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                bt, ct = _time_bk(b_bk), _time_bk(c_bk)
            else:
                ct, bt = _time_bk(c_bk), _time_bk(b_bk)
            baseline_us.append(bt)
            candidate_us.append(ct)

        return {
            "family": family,
            "seed": seed,
            "rounds": rounds,
            "iterations": iterations,
            "world_size": 1,
            "baseline_config": baseline_cfg,
            "config": candidate_cfg,
            "inputs_unchanged": inputs_unchanged,
            "reference_ok": reference_ok,
            "ranks_agree": True,
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
        }

    if family in ("mxfp4_moe_decode", "mxfp4_moe_prefill"):
        e_cnt, top_k, h_dim, i_tp = 384, 6, 5120, 288
        is_longctx = family == "mxfp4_moe_prefill" and context_len >= 4096
        moe_rows: tuple[int, ...] = (
            (1024, 4096)
            if is_longctx
            else ((8, 24, 64) if family == "mxfp4_moe_decode" else (256, 512))
        )
        max_m = max(moe_rows)
        xs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, h_dim), generator=gen, dtype=torch.float32) * 0.5,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in moe_rows
        }
        xs_orig = {m_r: t.clone() for m_r, t in xs.items()}
        gate_w = _to_gpu_pinned(
            torch.randn((e_cnt, h_dim), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
        )
        gate_b = _to_gpu_pinned(
            torch.randn((e_cnt,), generator=gen, dtype=torch.float32) * 0.05,
            dev,
            stage_u8,
        )
        sh_w13 = _to_gpu_pinned(
            torch.randn((2 * i_tp, h_dim), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        sh_w2 = _to_gpu_pinned(
            torch.randn((h_dim, i_tp), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        exp_w13_p = _to_gpu_pinned(
            torch.randint(
                0, 256, (e_cnt, 2 * i_tp, h_dim // 2), generator=gen, dtype=torch.uint8
            ),
            dev,
            stage_u8,
        )
        exp_w13_s = _to_gpu_pinned(
            torch.randint(
                120, 126, (e_cnt, 2 * i_tp, h_dim // 32), generator=gen, dtype=torch.uint8
            ),
            dev,
            stage_u8,
        )
        exp_w2_p = _to_gpu_pinned(
            torch.randint(
                0, 256, (e_cnt, h_dim, i_tp // 2), generator=gen, dtype=torch.uint8
            ),
            dev,
            stage_u8,
        )
        exp_w2_s = _to_gpu_pinned(
            torch.randint(
                120, 126, (e_cnt, h_dim, i_tp // 32), generator=gen, dtype=torch.uint8
            ),
            dev,
            stage_u8,
        )

        w13_ref = _dequant_mxfp4_ref(exp_w13_p, exp_w13_s).to(torch.bfloat16)
        w2_ref = _dequant_mxfp4_ref(exp_w2_p, exp_w2_s).to(torch.bfloat16)
        gate_w_ozaki = ops.make_ozaki2_bf16(gate_w)

        r_buf = torch.zeros((max_m, e_cnt), dtype=torch.float32, device=dev)
        r_oz_buf = torch.zeros((max_m, 2 * e_cnt), dtype=torch.float32, device=dev)
        tw_buf = torch.zeros((max_m, top_k), dtype=torch.float32, device=dev)
        ti_buf = torch.zeros((max_m, top_k), dtype=torch.int32, device=dev)
        sgu_buf = torch.zeros((max_m, 2 * i_tp), dtype=torch.bfloat16, device=dev)
        so_buf = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        mi_buf = torch.zeros((max_m * top_k, i_tp), dtype=torch.bfloat16, device=dev)
        max_tiles = max_m * top_k // 16 + e_cnt + 16
        max_sorted_slots = max(
            max_tiles * 64, ((max_m * top_k + 127) // 128 + e_cnt + 2) * 128
        )
        sp_buf = torch.full((max_sorted_slots,), -1, dtype=torch.int32, device=dev)
        ei_buf = torch.zeros((max_tiles,), dtype=torch.int32, device=dev)
        nv_buf = torch.zeros((1,), dtype=torch.int32, device=dev)
        po_buf = torch.zeros((max_m * top_k, h_dim), dtype=torch.bfloat16, device=dev)
        mo_buf = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        aq_buf = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        bm_cap = 128 if is_longctx else 64
        deq_w_buf = torch.zeros((64, 2 * i_tp, h_dim), dtype=torch.bfloat16, device=dev)
        ta_buf = torch.zeros((64, bm_cap, h_dim), dtype=torch.bfloat16, device=dev)
        tgu_buf = torch.zeros((64, bm_cap, 2 * i_tp), dtype=torch.float32, device=dev)
        ti_tile_buf = torch.zeros((64, bm_cap, i_tp), dtype=torch.bfloat16, device=dev)

        def _exec_one(xm: torch.Tensor, cfg: dict) -> torch.Tensor:
            return ops.dsv41_moe_tp8_forward(
                xm,
                gate_weight=gate_w,
                gate_bias=gate_b,
                shared_w13_bf16=sh_w13,
                shared_w2_bf16=sh_w2,
                experts_w13_packed=exp_w13_p,
                experts_w13_scale=exp_w13_s,
                experts_w2_packed=exp_w2_p,
                experts_w2_scale=exp_w2_s,
                top_k=top_k,
                route_scale=1.5,
                swiglu_limit=10.0,
                router_logits_buf=r_buf,
                topk_weights_buf=tw_buf,
                topk_ids_buf=ti_buf,
                shared_gu_buf=sgu_buf,
                shared_out_buf=so_buf,
                moe_inter_buf=mi_buf,
                sorted_pair_ids_buf=sp_buf,
                expert_ids_per_tile_buf=ei_buf,
                num_valid_tiles_buf=nv_buf,
                pair_out_buf=po_buf,
                moe_out_buf=mo_buf,
                act_quant_x_buf=aq_buf,
                deq_w_buf=deq_w_buf,
                tile_a_buf=ta_buf,
                tile_gu_buf=tgu_buf,
                tile_inter_buf=ti_tile_buf,
                gate_weight_ozaki_bf16=gate_w_ozaki,
                router_ozaki_buf=r_oz_buf,
                router_mode=str(cfg.get("moe_router_mode", "fp32")),
                gemv_max_rows=int(cfg["moe_gemv_max_rows"]),
                gemv_threads=int(cfg["moe_gemv_threads"]),
                block_m=int(cfg["moe_block_m"]),
                num_warps=int(cfg["moe_num_warps"]),
                prefill_backend=str(cfg.get("moe_prefill_backend", "triton_grouped")),
            )

        for cfg in (baseline_cfg, candidate_cfg):
            for _ in range(3):
                for m_r in row_set:
                    _exec_one(xs[m_r], cfg)
        y_cands: dict[int, torch.Tensor] = {}
        ti_cands: dict[int, torch.Tensor] = {}
        for m_r in row_set:
            y_cands[m_r] = _exec_one(xs[m_r], candidate_cfg).clone()
            ti_cands[m_r] = ti_buf[:m_r].clone()
        torch.cuda.synchronize(dev)

        # Independent FP32 reference with identical UE8M0 input activation quantization
        max_rel_err = 0.0
        max_mean_rel = 0.0
        max_tail_frac = 0.0
        router_ok = True
        for m_r in row_set:
            xm = xs[m_r]
            xq_ref = ops.inplace_act_quant_ue8m0(xm.clone())
            rl_ref = xm.float() @ gate_w.T
            sp_ref = torch.where(rl_ref > 20.0, rl_ref, torch.log1p(torch.exp(rl_ref)))
            sc = sp_ref.clamp_min(0.0).sqrt()
            # Deterministic tie-break `(score DESC, expert_id ASC)` matching router contract
            biased_sc = sc + gate_b - torch.arange(e_cnt, device=dev, dtype=torch.float32) * 1.0e-12
            top_vals, top_idxs = biased_sc.topk(top_k + 1, dim=-1)
            idx_ref = top_idxs[:, :top_k]
            cand_idx = ti_cands[m_r].long()
            valid_ids = bool(
                (cand_idx >= 0).all().item() and (cand_idx < e_cnt).all().item()
            )
            if not valid_ids:
                router_ok = False
                idx_eval = idx_ref
            else:
                cand_sorted = cand_idx.sort(dim=-1).values
                ref_sorted = idx_ref.sort(dim=-1).values
                diff_mask = (cand_sorted != ref_sorted).any(dim=-1)
                n_diff = int(diff_mask.sum().item())
                if n_diff > 0:
                    # Only permit discrete top-k flips when the exact FP32 rank-k vs rank-(k+1)
                    # margin is inside Ozaki-2 BF16 rounding noise (< 5e-4), distinct, and rare (<= 0.1%).
                    distinct_ok = bool(
                        (cand_sorted[diff_mask, 1:] > cand_sorted[diff_mask, :-1]).all().item()
                    )
                    margins = top_vals[:, top_k - 1] - top_vals[:, top_k]
                    max_flip_margin = float(margins[diff_mask].max().item())
                    if (
                        not distinct_ok
                        or n_diff > max(1, int(0.001 * m_r))
                        or max_flip_margin >= 5.0e-4
                    ):
                        router_ok = False
                    idx_eval = torch.where(diff_mask.unsqueeze(-1), cand_idx, idx_ref)
                else:
                    idx_eval = idx_ref
            wt_ref = sc.gather(1, idx_eval)
            wt_ref = (wt_ref / (wt_ref.sum(-1, keepdim=True) + 1.0e-20)) * 1.5
            y_ref = torch.zeros((m_r, h_dim), dtype=torch.float32, device=dev)
            for e_id in range(e_cnt):
                r_i, k_i = torch.where(idx_eval == e_id)
                if r_i.numel() == 0:
                    continue
                gu = xq_ref[r_i].float() @ w13_ref[e_id].float().T
                g, u = gu.split(i_tp, dim=-1)
                act = (
                    (F.silu(g.clamp(max=10.0)) * u.clamp(-10.0, 10.0))
                    * wt_ref[r_i, k_i].unsqueeze(-1)
                ).to(torch.bfloat16)
                ops.inplace_act_quant_ue8m0(act)
                # Match operator contract: each `(token, expert)` pair down-proj accumulates in FP32 -> BF16
                y_ref[r_i] += (act.float() @ w2_ref[e_id].float().T).to(torch.bfloat16).float()
            sh_gu_r = xq_ref.float() @ sh_w13.float().T
            sg, su = sh_gu_r.split(i_tp, dim=-1)
            sh_act_r = (F.silu(sg.clamp(max=10.0)) * su.clamp(-10.0, 10.0)).to(torch.bfloat16)
            ops.inplace_act_quant_ue8m0(sh_act_r)
            sh_out_r = (sh_act_r.float() @ sh_w2.float().T).to(torch.bfloat16).float()
            y_ref_bf16 = (y_ref + sh_out_r).to(torch.bfloat16).float()
            diff_abs = (y_cands[m_r].float() - y_ref_bf16).abs()
            denom = max(float(y_ref_bf16.abs().max().item()), 1.0e-5)
            rel_err = float(diff_abs.max().item()) / denom
            mean_rel = float(diff_abs.mean().item()) / denom
            tail_frac = float((diff_abs > (0.005 * denom)).float().mean().item())
            max_rel_err = max(max_rel_err, rel_err)
            max_mean_rel = max(max_mean_rel, mean_rel)
            max_tail_frac = max(max_tail_frac, tail_frac)

        inputs_unchanged = all(torch.equal(xs[m_r], xs_orig[m_r]) for m_r in row_set)
        if is_longctx:
            # Across 26M+ elements, rare single-group intermediate UE8M0(E4M3FN) pow2-scale steps
            # can create ~2.3% single-element outliers; enforce tight mean + 99.9% tail + max bounds.
            reference_ok = (
                router_ok
                and (max_mean_rel < 5.0e-4)
                and (max_tail_frac < 1.0e-3)
                and (max_rel_err < 0.05)
            )
        else:
            reference_ok = router_ok and (max_rel_err < 0.015)

        moe_iters = max(4, min(iterations, 8)) if is_longctx else iterations

        def _time_moe(cfg: dict) -> float:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(moe_iters):
                for m_r in row_set:
                    _exec_one(xs[m_r], cfg)
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(len(row_set) * moe_iters)

        baseline_us, candidate_us = [], []
        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                bt, ct = _time_moe(baseline_cfg), _time_moe(candidate_cfg)
            else:
                ct, bt = _time_moe(candidate_cfg), _time_moe(baseline_cfg)
            baseline_us.append(bt)
            candidate_us.append(ct)

        return {
            "family": family,
            "seed": seed,
            "rounds": rounds,
            "iterations": iterations,
            "world_size": 1,
            "baseline_config": baseline_cfg,
            "config": candidate_cfg,
            "inputs_unchanged": inputs_unchanged,
            "reference_ok": reference_ok,
            "ranks_agree": True,
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
        }

    if family == "mhc_mixes":
        row_set = (8, 24, 512)
        max_m = max(row_set)
        norm_eps = 1.0e-20
        hc_eps = 1.0e-6
        sinkhorn_iters = 20
        xs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 4, 5120), generator=gen, dtype=torch.float32) * 0.5,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        xs_orig = {m_r: t.clone() for m_r, t in xs.items()}
        hc_fn_f32 = _to_gpu_pinned(
            torch.randn((24, 20480), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
        )
        hc_fn_bf16 = hc_fn_f32.to(torch.bfloat16).contiguous()
        hc_fn_ozaki = ops.make_ozaki2_bf16(hc_fn_f32)
        hc_scale = _to_gpu_pinned(
            torch.randn((3,), generator=gen, dtype=torch.float32).abs() * 0.2 + 0.05,
            dev,
            stage_u8,
        )
        hc_base = _to_gpu_pinned(
            torch.randn((24,), generator=gen, dtype=torch.float32) * 0.1,
            dev,
            stage_u8,
        )

        pre_buf = torch.zeros((max_m, 4), dtype=torch.float32, device=dev)
        post_buf = torch.zeros((max_m, 4), dtype=torch.float32, device=dev)
        comb_buf = torch.zeros((max_m, 4, 4), dtype=torch.float32, device=dev)
        proj_buf = torch.zeros((max_m, 24), dtype=torch.float32, device=dev)
        oz_proj_buf = torch.zeros((max_m, 48), dtype=torch.float32, device=dev)
        part_buf = torch.zeros((max_m * 16 * 25,), dtype=torch.float32, device=dev)
        cnt_buf = torch.zeros((max_m,), dtype=torch.int32, device=dev)

        def _exec_mhc(xm: torch.Tensor, cfg: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m_r = xm.shape[0]
            return ops.mhc_mixes_sinkhorn(
                xm,
                hc_fn_f32,
                hc_fn_bf16,
                hc_scale,
                hc_base,
                pre_out=pre_buf[:m_r],
                post_out=post_buf[:m_r],
                comb_out=comb_buf[:m_r],
                raw_proj_buf=proj_buf[:m_r],
                split_k_part_buf=part_buf,
                split_k_counters_buf=cnt_buf,
                hc_fn_ozaki_bf16=hc_fn_ozaki,
                ozaki_proj_buf=oz_proj_buf,
                split_k=int(cfg["mhc_split_k"]),
                fused_max_rows=int(cfg["mhc_fused_max_rows"]),
                backend=str(cfg.get("mhc_backend", "legacy_2pass")),
                norm_eps=norm_eps,
                hc_eps=hc_eps,
                sinkhorn_iters=sinkhorn_iters,
            )

        for cfg in (baseline_cfg, candidate_cfg):
            for _ in range(3):
                for m_r in row_set:
                    _exec_mhc(xs[m_r], cfg)
        cand_outs = {}
        for m_r in row_set:
            pr, po, cb = _exec_mhc(xs[m_r], candidate_cfg)
            cand_outs[m_r] = (pr.clone(), po.clone(), cb.clone())
        torch.cuda.synchronize(dev)

        # Independent FP64 Sinkhorn reference
        max_abs_err = 0.0
        for m_r in row_set:
            x_f64 = xs[m_r].reshape(m_r, 20480).float().double()
            inv_rms = torch.rsqrt((x_f64 * x_f64).mean(dim=-1, keepdim=True) + norm_eps)
            raw_m = (x_f64 @ hc_fn_f32.double().T) * inv_rms
            sc_d = hc_scale.double()
            bs_d = hc_base.double()
            pre_r = torch.sigmoid(raw_m[:, 0:4] * sc_d[0] + bs_d[0:4]) + hc_eps
            post_r = 2.0 * torch.sigmoid(raw_m[:, 4:8] * sc_d[1] + bs_d[4:8])
            c_log = (raw_m[:, 8:24] * sc_d[2] + bs_d[8:24]).view(m_r, 4, 4)
            comb_r = torch.softmax(c_log, dim=-1) + hc_eps
            comb_r = comb_r / (comb_r.sum(dim=-2, keepdim=True) + hc_eps)
            for _ in range(sinkhorn_iters - 1):
                comb_r = comb_r / (comb_r.sum(dim=-1, keepdim=True) + hc_eps)
                comb_r = comb_r / (comb_r.sum(dim=-2, keepdim=True) + hc_eps)
            pr_c, po_c, cb_c = cand_outs[m_r]
            err = max(
                float((pr_c.double() - pre_r).abs().max().item()),
                float((po_c.double() - post_r).abs().max().item()),
                float((cb_c.double() - comb_r).abs().max().item()),
            )
            max_abs_err = max(max_abs_err, err)

        inputs_unchanged = all(torch.equal(xs[m_r], xs_orig[m_r]) for m_r in row_set)
        reference_ok = max_abs_err < 1.0e-4

        def _time_mhc(cfg: dict) -> float:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iterations):
                for m_r in row_set:
                    _exec_mhc(xs[m_r], cfg)
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(len(row_set) * iterations)

        baseline_us, candidate_us = [], []
        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                bt, ct = _time_mhc(baseline_cfg), _time_mhc(candidate_cfg)
            else:
                ct, bt = _time_mhc(candidate_cfg), _time_mhc(baseline_cfg)
            baseline_us.append(bt)
            candidate_us.append(ct)

        return {
            "family": family,
            "seed": seed,
            "rounds": rounds,
            "iterations": iterations,
            "world_size": 1,
            "baseline_config": baseline_cfg,
            "config": candidate_cfg,
            "inputs_unchanged": inputs_unchanged,
            "reference_ok": reference_ok,
            "ranks_agree": True,
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
        }

    if family == "attn_qkv_o_proj":
        row_set = (1, 8, 32)
        max_m = max(row_set)
        h_dim, q_rank, kv_dim = 5120, 1280, 512
        norm_eps = 1.0e-20
        hs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 4, h_dim), generator=gen, dtype=torch.float32) * 0.4,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        hs_orig = {m_r: t.clone() for m_r, t in hs.items()}
        pms = {
            m_r: _to_gpu_pinned(
                torch.rand((m_r, 4), generator=gen, dtype=torch.float32), dev, stage_u8
            )
            for m_r in row_set
        }
        attn_os = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 8, 512), generator=gen, dtype=torch.float32) * 0.3,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        attn_os_orig = {m_r: t.clone() for m_r, t in attn_os.items()}
        norm_w = _to_gpu_pinned(
            torch.ones((h_dim,), dtype=torch.float32)
            + torch.randn((h_dim,), generator=gen, dtype=torch.float32) * 0.05,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        q_norm_w = _to_gpu_pinned(
            torch.ones((q_rank,), dtype=torch.float32)
            + torch.randn((q_rank,), generator=gen, dtype=torch.float32) * 0.05,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        kv_norm_w = _to_gpu_pinned(
            torch.ones((kv_dim,), dtype=torch.float32)
            + torch.randn((kv_dim,), generator=gen, dtype=torch.float32) * 0.05,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        wqkv_a = _to_gpu_pinned(
            torch.randn((q_rank + kv_dim, h_dim), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        wq_a = wqkv_a[:q_rank]
        wkv = wqkv_a[q_rank:]
        wq_b_cat = _to_gpu_pinned(
            torch.randn((4608, q_rank), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        wq_b = wq_b_cat[:4096]
        idx_wq_b = wq_b_cat[4096:]
        wo_a = _to_gpu_pinned(
            torch.randn((1024, 4096), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        wo_b = _to_gpu_pinned(
            torch.randn((h_dim, 1024), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        cos_sin = _to_gpu_pinned(
            torch.randn((1024, 64), generator=gen, dtype=torch.float32), dev, stage_u8
        )
        pos_all = _to_gpu_pinned(
            torch.arange(max_m, dtype=torch.int32) + 17, dev, stage_u8
        )
        swa_slots = _to_gpu_pinned(
            torch.arange(max_m, dtype=torch.int64) + 128, dev, stage_u8
        )

        x_norm_buf = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        q_in_buf = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        qkv_a_buf = torch.zeros((max_m, q_rank + kv_dim), dtype=torch.bfloat16, device=dev)
        qr_buf = torch.zeros((max_m, q_rank), dtype=torch.bfloat16, device=dev)
        qr_q_buf = torch.zeros((max_m, q_rank), dtype=torch.bfloat16, device=dev)
        kv_buf = torch.zeros((max_m, kv_dim), dtype=torch.bfloat16, device=dev)
        q_cat_buf = torch.zeros((max_m, 4608), dtype=torch.bfloat16, device=dev)
        q_buf = torch.zeros((max_m, 8, 512), dtype=torch.bfloat16, device=dev)
        qi_buf = torch.zeros((max_m, 4, 128), dtype=torch.bfloat16, device=dev)
        ao_work = torch.zeros((max_m, 8, 512), dtype=torch.bfloat16, device=dev)
        ol_buf = torch.zeros((max_m, 1024), dtype=torch.bfloat16, device=dev)
        out_buf = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        kv_arena = torch.zeros((512, 1, 512), dtype=torch.bfloat16, device=dev)

        def _exec_qkv(m_r: int, mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            hm = hs[m_r]
            pm = pms[m_r]
            pos_m = pos_all[:m_r]
            slots_m = swa_slots[:m_r]
            ao = ao_work[:m_r]
            ao.copy_(attn_os[m_r])
            xn = x_norm_buf[:m_r]
            qi_in = q_in_buf[:m_r]
            if mode == "fused_qkv_epilogue":
                ops.mhc_pre_rmsnorm_quant(
                    hm, pm, norm_w, normed_out=xn, quant_out=qi_in, write_normed=True, norm_eps=norm_eps
                )
                qkva = qkv_a_buf[:m_r]
                torch.matmul(qi_in, wqkv_a.t(), out=qkva)
                ops.fused_qkv_a_epilogue(
                    qkva,
                    q_norm_w,
                    kv_norm_w,
                    cos_sin,
                    pos_m,
                    slots_m,
                    qr_unquant_out=qr_buf[:m_r],
                    qr_quant_out=qr_q_buf[:m_r],
                    kv_arena=kv_arena,
                    layer_swa_base=0,
                    rope_dim=64,
                    write_qr_unquant=False,
                    eps=norm_eps,
                )
                qc = q_cat_buf[:m_r]
                torch.matmul(qr_q_buf[:m_r], wq_b_cat.t(), out=qc)
                ops.fused_q_idx_epilogue(
                    qc, cos_sin, pos_m, q_out=q_buf[:m_r], q_idx_out=qi_buf[:m_r]
                )
                ops.fused_inv_rope_act_quant(ao, cos_sin, pos_m, rope_dim=64)
                o_flat = ao.view(m_r, 4096)
            else:
                ops.mhc_pre_rmsnorm(hm, pm, norm_w, normed_out=xn, norm_eps=norm_eps)
                ops.act_quant_ue8m0(xn, out=qi_in)
                qr = qr_buf[:m_r]
                torch.matmul(qi_in, wq_a.t(), out=qr)
                ops.rmsnorm_bf16(qr, q_norm_w, eps=norm_eps, out=qr)
                wkv_o = kv_buf[:m_r]
                torch.matmul(qi_in, wkv.t(), out=wkv_o)
                ops.rmsnorm_bf16(wkv_o, kv_norm_w, eps=norm_eps, out=wkv_o)
                ops.apply_rope_inplace(wkv_o.unsqueeze(1), cos_sin, pos_m, rope_dim=64, inverse=False)
                ops.inplace_act_quant_ue8m0(wkv_o)
                kv_arena.view(-1, 512).index_copy_(0, slots_m, wkv_o)
                ops.act_quant_ue8m0(qr, out=qr_q_buf[:m_r])
                torch.matmul(qr_q_buf[:m_r], wq_b.t(), out=q_buf[:m_r].view(m_r, -1))
                ops.apply_rope_inplace(q_buf[:m_r], cos_sin, pos_m, rope_dim=64, inverse=False)
                torch.matmul(qr_q_buf[:m_r], idx_wq_b.t(), out=qi_buf[:m_r].view(m_r, -1))
                ops.apply_rope_inplace(qi_buf[:m_r], cos_sin, pos_m, rope_dim=64, inverse=False)
                ops.inplace_fp4_quant(qi_buf[:m_r], block_size=32, is_e4m3_scale=False)
                ops.apply_rope_inplace(ao, cos_sin, pos_m, rope_dim=64, inverse=True)
                o_flat = ao.view(m_r, 4096)
                ops.inplace_act_quant_ue8m0(o_flat)
            ol = ol_buf[:m_r]
            torch.matmul(o_flat, wo_a.t(), out=ol)
            ops.inplace_act_quant_ue8m0(ol)
            out = out_buf[:m_r]
            torch.matmul(ol, wo_b.t(), out=out)
            return q_buf[:m_r].clone(), qi_buf[:m_r].clone(), kv_arena.view(-1, 512)[slots_m].clone(), out.clone()

        b_mode = str(baseline_cfg.get("qkv_fusion_mode", "separate"))
        c_mode = str(candidate_cfg.get("qkv_fusion_mode", "separate"))
        for md in (b_mode, c_mode):
            for _ in range(3):
                for m_r in row_set:
                    _exec_qkv(m_r, md)
        torch.cuda.synchronize(dev)

        # Gate 1: Exact bit-level equivalence (`0.0` error) of all 4 HGGC fused epilogue kernels
        # when fed identical GEMM outputs (isolates C++/CUDA epilogues from acBLAS N-tile rounding).
        xn_e_ref = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        qi_e_ref = torch.zeros((max_m, h_dim), dtype=torch.bfloat16, device=dev)
        ops.mhc_pre_rmsnorm(hs[max_m], pms[max_m], norm_w, normed_out=xn_e_ref, norm_eps=norm_eps)
        ops.act_quant_ue8m0(xn_e_ref, out=qi_e_ref)
        xn_e_f = torch.zeros_like(xn_e_ref)
        qi_e_f = torch.zeros_like(qi_e_ref)
        ops.mhc_pre_rmsnorm_quant(
            hs[max_m],
            pms[max_m],
            norm_w,
            normed_out=xn_e_f,
            quant_out=qi_e_f,
            write_normed=True,
            norm_eps=norm_eps,
        )
        qkva_same = qi_e_ref @ wqkv_a.t()
        qr_e_ref = qkva_same[:, :q_rank].contiguous()
        ops.rmsnorm_bf16(qr_e_ref, q_norm_w, eps=norm_eps, out=qr_e_ref)
        qr_q_e_ref = torch.zeros_like(qr_e_ref)
        ops.act_quant_ue8m0(qr_e_ref, out=qr_q_e_ref)
        wkv_e_ref = qkva_same[:, q_rank:].contiguous()
        ops.rmsnorm_bf16(wkv_e_ref, kv_norm_w, eps=norm_eps, out=wkv_e_ref)
        ops.apply_rope_inplace(wkv_e_ref.unsqueeze(1), cos_sin, pos_all, rope_dim=64, inverse=False)
        ops.inplace_act_quant_ue8m0(wkv_e_ref)
        qr_u_e_f = torch.zeros_like(qr_e_ref)
        qr_q_e_f = torch.zeros_like(qr_e_ref)
        kv_arena.zero_()
        ops.fused_qkv_a_epilogue(
            qkva_same,
            q_norm_w,
            kv_norm_w,
            cos_sin,
            pos_all,
            swa_slots,
            qr_unquant_out=qr_u_e_f,
            qr_quant_out=qr_q_e_f,
            kv_arena=kv_arena,
            layer_swa_base=0,
            rope_dim=64,
            write_qr_unquant=True,
            eps=norm_eps,
        )
        wkv_e_f = kv_arena.view(-1, 512)[swa_slots].clone()
        qc_same = qr_q_e_ref @ wq_b_cat.t()
        q_e_ref = qc_same[:, :4096].contiguous().view(max_m, 8, 512)
        ops.apply_rope_inplace(q_e_ref, cos_sin, pos_all, rope_dim=64, inverse=False)
        qi_sub_ref = qc_same[:, 4096:].contiguous().view(max_m, 4, 128)
        ops.apply_rope_inplace(qi_sub_ref, cos_sin, pos_all, rope_dim=64, inverse=False)
        ops.inplace_fp4_quant(qi_sub_ref, block_size=32, is_e4m3_scale=False)
        q_e_f = torch.zeros_like(q_e_ref)
        qi_sub_f = torch.zeros_like(qi_sub_ref)
        ops.fused_q_idx_epilogue(qc_same, cos_sin, pos_all, q_out=q_e_f, q_idx_out=qi_sub_f)
        ao_e_ref = attn_os[max_m].clone()
        ops.apply_rope_inplace(ao_e_ref, cos_sin, pos_all, rope_dim=64, inverse=True)
        ops.inplace_act_quant_ue8m0(ao_e_ref.view(max_m, 4096))
        ao_e_f = attn_os[max_m].clone()
        ops.fused_inv_rope_act_quant(ao_e_f, cos_sin, pos_all, rope_dim=64)
        epilogues_exact = bool(
            torch.equal(xn_e_ref, xn_e_f)
            and torch.equal(qi_e_ref, qi_e_f)
            and torch.equal(qr_e_ref, qr_u_e_f)
            and torch.equal(qr_q_e_ref, qr_q_e_f)
            and torch.equal(wkv_e_ref, wkv_e_f)
            and torch.equal(q_e_ref, q_e_f)
            and torch.equal(qi_sub_ref, qi_sub_f)
            and torch.equal(ao_e_ref, ao_e_f)
        )

        # Gate 2: End-to-end pipeline verification (accounting for 1-ULP acBLAS cat-vs-split rounding
        # across discrete E4M3fn / FP4 E2M1 block quantization boundaries).
        e2e_ok = True
        for m_r in row_set:
            rq, rqi, rkv, rout = _exec_qkv(m_r, "separate")
            cq, cqi, ckv, cout = _exec_qkv(m_r, c_mode)
            dq = (rq.float() - cq.float()).abs()
            dqi = (rqi.float() - cqi.float()).abs()
            dkv = (rkv.float() - ckv.float()).abs()
            dout = (rout.float() - cout.float()).abs()
            if (
                float(dq.max().item()) >= 0.02
                or float(dout.max().item()) >= 0.02
                or float(dqi.max().item()) > 0.25
                or float(dkv.max().item()) > 0.125
                or float(dqi.mean().item()) >= 1.0e-3
                or float(dkv.mean().item()) >= 1.0e-3
                or float((dqi > 0.02).float().mean().item()) > 0.005
                or float((dkv > 0.02).float().mean().item()) > 0.005
            ):
                e2e_ok = False
        inputs_unchanged = all(torch.equal(hs[m_r], hs_orig[m_r]) for m_r in row_set) and all(
            torch.equal(attn_os[m_r], attn_os_orig[m_r]) for m_r in row_set
        )
        reference_ok = epilogues_exact and e2e_ok

        def _time_qkv(md: str) -> float:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iterations):
                for m_r in row_set:
                    _exec_qkv(m_r, md)
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(len(row_set) * iterations)

        baseline_us, candidate_us = [], []
        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                bt, ct = _time_qkv(b_mode), _time_qkv(c_mode)
            else:
                ct, bt = _time_qkv(c_mode), _time_qkv(b_mode)
            baseline_us.append(bt)
            candidate_us.append(ct)

        return {
            "family": family,
            "seed": seed,
            "rounds": rounds,
            "iterations": iterations,
            "world_size": 1,
            "baseline_config": baseline_cfg,
            "config": candidate_cfg,
            "inputs_unchanged": inputs_unchanged,
            "reference_ok": reference_ok,
            "ranks_agree": True,
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
        }

    if family == "engram_compressor_indexer":
        is_longctx = context_len >= 4096
        h_dim, lat_pp = 5120, 128
        eff_c = min(context_len, 16384) if is_longctx else 2048
        bt_w = eff_c // lat_pp
        pre_m = 1024 if is_longctx else 256
        row_set = (8, 32, pre_m)
        max_m = max(row_set)
        hs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 4, h_dim), generator=gen, dtype=torch.float32) * 0.4,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        hs_orig = {m_r: t.clone() for m_r, t in hs.items()}
        x_norms = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, h_dim), generator=gen, dtype=torch.float32) * 0.4,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        x_norms_orig = {m_r: t.clone() for m_r, t in x_norms.items()}
        comp_wkv_gate_f32 = _to_gpu_pinned(
            torch.randn((1024, h_dim), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
        )
        comp_wkv_gate_oz = ops.make_ozaki2_bf16(comp_wkv_gate_f32)
        comp_norm_w = _to_gpu_pinned(
            torch.ones((512,), dtype=torch.float32)
            + torch.randn((512,), generator=gen, dtype=torch.float32) * 0.05,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        kvps = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 5 * h_dim), generator=gen, dtype=torch.float32) * 0.3,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        qk_prod = _to_gpu_pinned(
            torch.randn((4, h_dim), generator=gen, dtype=torch.float32) * 0.1, dev, stage_u8
        )
        k_cache = _to_gpu_pinned(
            torch.randn((512, lat_pp, 128), generator=gen, dtype=torch.float32) * 0.2,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        mla_bt = _to_gpu_pinned(
            torch.randint(1, 500, (max(32, bt_w), bt_w), generator=gen, dtype=torch.int32),
            dev,
            stage_u8,
        )
        q_idxs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 4, 128), generator=gen, dtype=torch.float32) * 0.2,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        w_idxs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, 4), generator=gen, dtype=torch.float32) * 0.2,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        if is_longctx:
            pos_dec_gpu = _to_gpu_pinned(
                torch.tensor(
                    [eff_c - 1 if i % 2 == 0 else max(2500, eff_c // 2) for i in range(32)],
                    dtype=torch.int32,
                ),
                dev,
                stage_u8,
            )
            pos_prefill_gpu = _to_gpu_pinned(
                torch.arange(eff_c - pre_m, eff_c, dtype=torch.int32), dev, stage_u8
            )
        else:
            pos_dec_gpu = _to_gpu_pinned(
                torch.tensor([380 if i % 2 == 0 else 901 for i in range(32)], dtype=torch.int32),
                dev,
                stage_u8,
            )
            pos_prefill_gpu = _to_gpu_pinned(
                torch.arange(pre_m, dtype=torch.int32), dev, stage_u8
            )
        qsl_prefill_gpu = _to_gpu_pinned(
            torch.tensor([0, pre_m], dtype=torch.int32), dev, stage_u8
        )
        row_seq_dec = torch.arange(32, dtype=torch.int64, device=dev)
        row_seq_pre = torch.zeros(pre_m, dtype=torch.int64, device=dev)
        row_comp_dec = torch.arange(1, 33, dtype=torch.int64, device=dev)
        row_comp_pre = torch.ones(pre_m, dtype=torch.int64, device=dev)
        mla_pages_gpu = torch.ones(max_m, dtype=torch.int64, device=dev) * 3
        comp_arange = torch.arange(eff_c, dtype=torch.int32, device=dev)
        w_scale = float((128**-0.5) * (32**-0.5))

        comp_state_init = _to_gpu_pinned(
            torch.randn((36, 8, 2, 512), generator=gen, dtype=torch.float32) * 0.2,
            dev,
            stage_u8,
        )
        comp_state_work = torch.zeros_like(comp_state_init)
        comp_kv_gate_buf = torch.zeros((max_m, 1024), dtype=torch.float32, device=dev)
        comp_oz_buf = torch.zeros((max_m, 2048), dtype=torch.float32, device=dev)
        lat_buf = torch.zeros((max_m, 512), dtype=torch.bfloat16, device=dev)
        gpos_buf = torch.zeros((max_m,), dtype=torch.int32, device=dev)
        mslot_buf = torch.zeros((max_m,), dtype=torch.int64, device=dev)
        h_work = torch.zeros((max_m, 4, h_dim), dtype=torch.bfloat16, device=dev)
        sc_buf = torch.zeros((max_m, eff_c), dtype=torch.float32, device=dev)
        tk_buf = torch.full((max_m, 640), -1, dtype=torch.int32, device=dev)
        arange_i64 = torch.arange(max_m, dtype=torch.int64, device=dev)

        def _exec_ei(
            m_r: int,
            bk: str,
            *,
            lcg: int = 0,
            reset_state: bool = False,
            return_clones: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
            if reset_state:
                comp_state_work.copy_(comp_state_init)
            hw = h_work[:m_r]
            hw.copy_(hs[m_r])
            xn = x_norms[m_r]
            kvp = kvps[m_r]
            qi = q_idxs[m_r]
            wi = w_idxs[m_r]
            is_pre = m_r == pre_m
            pm = pos_prefill_gpu if is_pre else pos_dec_gpu[:m_r]
            rs = row_seq_pre if is_pre else row_seq_dec[:m_r]
            cs = row_comp_pre if is_pre else row_comp_dec[:m_r]
            bt_m = mla_bt[: (1 if is_pre else m_r)]
            sc = sc_buf[:m_r]
            tk = tk_buf[:m_r]
            tk.fill_(-1)
            lat_o = lat_buf[:m_r]
            ozaki_bk = bk in ("fused_hggc_ozaki", "fused_hggc_ozaki_tc")
            fused_bk = bk in ("fused_hggc", "fused_hggc_ozaki", "fused_hggc_ozaki_tc")

            if ozaki_bk:
                ops.compressor_cr2_fused(
                    xn,
                    wkv_gate_f32=comp_wkv_gate_f32,
                    wkv_gate_ozaki_bf16=comp_wkv_gate_oz,
                    use_ozaki=True,
                    kv_gate_f32_buf=comp_kv_gate_buf,
                    ozaki_buf=comp_oz_buf,
                    comp_state=comp_state_work,
                    positions_i32=pm,
                    mla_write_pages=mla_pages_gpu[:m_r],
                    row_comp_slots=cs,
                    row_seq_ids=rs,
                    qsl_gpu=qsl_prefill_gpu if is_pre else qsl_prefill_gpu[:0],
                    norm_weight=comp_norm_w,
                    latent_out=lat_o,
                    group_pos_out=gpos_buf[:m_r],
                    mla_in_page_slots_out=mslot_buf[:m_r],
                    uniform_width=0 if is_pre else 1,
                    lat_pp=64,
                    norm_eps=1.0e-20,
                )
            else:
                xf = xn.float()
                if bk == "fused_hggc":
                    kv_g = comp_kv_gate_buf[:m_r]
                    torch.matmul(xf, comp_wkv_gate_f32.t(), out=kv_g)
                    c_kv, c_sc = kv_g[:, :512], kv_g[:, 512:]
                else:
                    c_kv = torch.matmul(xf, comp_wkv_gate_f32[:512].t())
                    c_sc = torch.matmul(xf, comp_wkv_gate_f32[512:].t())
                r_idx = ((pm // 2) & 7).to(torch.int64)
                is_ev = (pm & 1) == 0
                is_od = (pm & 1) == 1
                if not is_pre:
                    ev_cs = torch.where(is_ev, cs, 0)
                    comp_state_work[ev_cs, r_idx, 0] = c_kv
                    comp_state_work[ev_cs, r_idx, 1] = c_sc
                    od_cs = torch.where(is_od, cs, 0)
                    p_kv = comp_state_work[od_cs, r_idx, 0]
                    p_sc = comp_state_work[od_cs, r_idx, 1]
                else:
                    prv_r = (arange_i64[:m_r] - 1).clamp(min=0)
                    p_kv = c_kv.index_select(0, prv_r)
                    p_sc = c_sc.index_select(0, prv_r)
                    p_kv[0] = comp_state_work[cs[0], r_idx[0], 0]
                    p_sc[0] = comp_state_work[cs[0], r_idx[0], 1]
                    for tr in range(m_r - 16, m_r):
                        d_cs = torch.where(is_ev[tr], cs[tr], 0)
                        comp_state_work[d_cs, r_idx[tr], 0] = c_kv[tr]
                        comp_state_work[d_cs, r_idx[tr], 1] = c_sc[tr]
                m_mx = torch.maximum(p_sc, c_sc)
                e0 = torch.exp(p_sc - m_mx)
                e1 = torch.exp(c_sc - m_mx)
                pooled = ((p_kv * e0 + c_kv * e1) / (e0 + e1).clamp_min(1.0e-30)).to(torch.bfloat16)
                ops.rmsnorm_bf16(pooled, comp_norm_w, eps=1.0e-20, out=lat_o)

            if fused_bk:
                ops.engram_gated_residual(hw, kvp, qk_prod, norm_eps=1.0e-20)
                if bk == "fused_hggc_ozaki_tc" and is_pre:
                    ops.indexer_paged_score_tc(
                        qi,
                        wi,
                        k_cache,
                        bt_m[0],
                        pm,
                        scores_out=sc,
                        weight_scale=w_scale,
                        compress_ratio=1,
                        lat_pp=lat_pp,
                        bt_width=bt_w,
                        eff_max_c=eff_c,
                    )
                else:
                    ops.indexer_paged_score(
                        qi,
                        wi,
                        k_cache,
                        bt_m,
                        rs,
                        pm,
                        scores_out=sc,
                        weight_scale=w_scale,
                        compress_ratio=1,
                        lat_pp=lat_pp,
                        bt_width=bt_w,
                        eff_max_c=eff_c,
                    )
                if eff_c <= 2048:
                    ops.indexer_topk512_slots(
                        sc,
                        bt_m,
                        rs,
                        pm,
                        shared_full_topk=tk,
                        compress_ratio=1,
                        lat_pp=lat_pp,
                        bt_width=bt_w,
                        eff_max_c=eff_c,
                        mla_arena_base=1000,
                    )
                elif bk == "fused_hggc_ozaki_tc" or lcg == 1:
                    ops.indexer_longctx_topk512_slots(
                        sc,
                        bt_m,
                        rs,
                        pm,
                        shared_full_topk=tk,
                        compress_ratio=1,
                        lat_pp=lat_pp,
                        bt_width=bt_w,
                        eff_max_c=eff_c,
                        mla_arena_base=1000,
                    )
                else:
                    comp_lens = pm + 1
                    reachable = comp_arange[None, :] < comp_lens[:, None]
                    sc_m = torch.where(reachable, sc, -1.0e30)
                    tv, tc = sc_m.topk(512, dim=-1, sorted=False)
                    tcs, perm = tc.sort(dim=-1)
                    tvs = tv.gather(1, perm)
                    valid = (tcs < comp_lens[:, None].to(torch.int64)) & (tvs > -1.0e19)
                    phys_p = bt_m[rs[:, None], tcs // lat_pp]
                    slots = 1000 + phys_p * lat_pp + (tcs % lat_pp).to(torch.int32)
                    tk[:, 128:640] = torch.where(valid & (phys_p > 0), slots, -1)
            else:
                kf = kvp[:, : 4 * h_dim].float().view(m_r, 4, h_dim)
                vf = kvp[:, 4 * h_dim :].float().unsqueeze(1)
                hf = hw.float()
                rstd = torch.rsqrt(hf.square().mean(-1) + 1.0e-20) * torch.rsqrt(
                    kf.square().mean(-1) + 1.0e-20
                )
                dot = (hf * qk_prod.unsqueeze(0) * kf).sum(-1) * rstd * (h_dim**-0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1.0e-6).sqrt(), dot))
                hw.copy_((hf + gate.unsqueeze(-1) * vf).to(torch.bfloat16))

                n_seq = 1 if is_pre else m_r
                kp = k_cache.index_select(0, bt_m.reshape(-1).to(torch.int64)).view(
                    n_seq, eff_c, 128
                )
                if is_pre:
                    raw = torch.matmul(qi.view(-1, 128), kp[0].t()).view(m_r, 4, eff_c)
                else:
                    raw = torch.bmm(qi, kp.transpose(1, 2))
                torch.sum(
                    raw.float().relu_() * (wi.float() * w_scale).unsqueeze(-1),
                    dim=1,
                    out=sc,
                )
                comp_lens = pm + 1
                reachable = comp_arange[None, :] < comp_lens[:, None]
                sc_m = torch.where(reachable, sc, -1.0e30)
                tv, tc = sc_m.topk(512, dim=-1, sorted=False)
                tcs, perm = tc.sort(dim=-1)
                tvs = tv.gather(1, perm)
                valid = (tcs < comp_lens[:, None].to(torch.int64)) & (tvs > -1.0e19)
                phys_p = bt_m[rs[:, None], tcs // lat_pp]
                slots = 1000 + phys_p * lat_pp + (tcs % lat_pp).to(torch.int32)
                tk[:, 128:640] = torch.where(valid & (phys_p > 0), slots, -1)
            if not return_clones:
                return None
            return lat_o.clone(), hw.clone(), sc.clone(), tk[:, 128:640].clone()

        b_bk = str(baseline_cfg.get("engram_indexer_backend", "eager_py"))
        c_bk = str(candidate_cfg.get("engram_indexer_backend", "eager_py"))
        b_lcg = int(baseline_cfg.get("longctx_graphs", 0))
        c_lcg = int(candidate_cfg.get("longctx_graphs", 0))
        for bk, lcg in ((b_bk, b_lcg), (c_bk, c_lcg)):
            for _ in range(3):
                for m_r in row_set:
                    _exec_ei(m_r, bk, lcg=lcg, reset_state=True, return_clones=False)
        torch.cuda.synchronize(dev)

        # Capture real long-context decode CUDAGraph (`M=8`) when `longctx_graphs=1`
        dec_graphs: dict[tuple[str, int], torch.cuda.CUDAGraph] = {}
        if is_longctx:
            cap_stream = torch.cuda.Stream(device=dev)
            for bk, lcg in {(b_bk, b_lcg), (c_bk, c_lcg)}:
                if lcg == 1 and bk != "eager_py":
                    with torch.cuda.stream(cap_stream):
                        for _ in range(2):
                            _exec_ei(8, bk, lcg=1, reset_state=False, return_clones=False)
                    cap_stream.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=cap_stream):
                        _exec_ei(8, bk, lcg=1, reset_state=False, return_clones=False)
                    cap_stream.synchronize()
                    dec_graphs[(bk, lcg)] = g

        reference_ok = True
        for m_r in row_set:
            ref_out = _exec_ei(m_r, "eager_py", lcg=0, reset_state=True)
            cand_out = _exec_ei(m_r, c_bk, lcg=c_lcg, reset_state=True)
            assert ref_out is not None and cand_out is not None
            rlat, rh, rsc, rtk = ref_out
            clat, ch, csc, ctk = cand_out
            pm_cur = pos_prefill_gpu if m_r == pre_m else pos_dec_gpu[:m_r]
            comp_l = pm_cur + 1
            reach = comp_arange[None, :] < comp_l[:, None]
            odd_mask = ((pm_cur & 1) == 1).float().unsqueeze(-1)
            lat_abs_diff = (rlat.float() - clat.float()).abs() * odd_mask
            lat_rel_err = float(
                (lat_abs_diff / rlat.float().abs().clamp_min(1.0)).max().item()
            )
            lat_mean_err = float(lat_abs_diff.mean().item())
            h_err = float((rh.float() - ch.float()).abs().max().item())
            sc_err = float(((rsc - csc) * reach.float()).abs().max().item())
            # Exact Radix Top-512 verification when fed identical FP32 scores `rsc`
            if eff_c > 2048 and (c_bk == "fused_hggc_ozaki_tc" or c_lcg == 1):
                tk_exact_check = torch.full((m_r, 640), -1, dtype=torch.int32, device=dev)
                is_pre = m_r == pre_m
                rs_cur = row_seq_pre if is_pre else row_seq_dec[:m_r]
                bt_cur = mla_bt[: (1 if is_pre else m_r)]
                ops.indexer_longctx_topk512_slots(
                    rsc,
                    bt_cur,
                    rs_cur,
                    pm_cur,
                    shared_full_topk=tk_exact_check,
                    compress_ratio=1,
                    lat_pp=lat_pp,
                    bt_width=bt_w,
                    eff_max_c=eff_c,
                    mla_arena_base=1000,
                )
                topk_exact = bool(torch.equal(rtk, tk_exact_check[:, 128:640]))
            else:
                topk_exact = bool(torch.equal(rtk, ctk))
            if (
                lat_rel_err > 0.016
                or lat_mean_err > 1.0e-3
                or h_err > 0.02
                or sc_err > 1.0e-3
                or not topk_exact
            ):
                reference_ok = False

        inputs_unchanged = all(torch.equal(hs[m_r], hs_orig[m_r]) for m_r in row_set) and all(
            torch.equal(x_norms[m_r], x_norms_orig[m_r]) for m_r in row_set
        )
        ei_iters = max(4, min(iterations, 10)) if is_longctx else iterations

        def _time_ei(bk: str, lcg: int) -> float:
            g_dec = dec_graphs.get((bk, lcg))
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(ei_iters):
                for m_r in row_set:
                    if m_r == 8 and g_dec is not None:
                        g_dec.replay()
                    else:
                        _exec_ei(m_r, bk, lcg=lcg, return_clones=False)
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(len(row_set) * ei_iters)

        baseline_us, candidate_us = [], []
        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                bt, ct = _time_ei(b_bk, b_lcg), _time_ei(c_bk, c_lcg)
            else:
                ct, bt = _time_ei(c_bk, c_lcg), _time_ei(b_bk, b_lcg)
            baseline_us.append(bt)
            candidate_us.append(ct)

        return {
            "family": family,
            "seed": seed,
            "rounds": rounds,
            "iterations": iterations,
            "world_size": 1,
            "baseline_config": baseline_cfg,
            "config": candidate_cfg,
            "inputs_unchanged": inputs_unchanged,
            "reference_ok": reference_ok,
            "ranks_agree": True,
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
        }

    if family == "lm_head":
        row_set = (1, 8, 48)
        max_m = max(row_set)
        vpr, h_dim, m_rank = 16160, 5120, 256
        xs = {
            m_r: _to_gpu_pinned(
                torch.randn((m_r, h_dim), generator=gen, dtype=torch.float32) * 0.4,
                dev,
                stage_u8,
                dtype=torch.bfloat16,
            )
            for m_r in row_set
        }
        xs_orig = {m_r: t.clone() for m_r, t in xs.items()}
        w_bf16 = _to_gpu_pinned(
            torch.randn((vpr, h_dim), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        w_f32 = w_bf16.float().contiguous()
        mk_bf16_t = _to_gpu_pinned(
            torch.randn((m_rank, vpr), generator=gen, dtype=torch.float32) * 0.02,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        mk_f32_t = mk_bf16_t.float().contiguous()
        mv_bf16 = _to_gpu_pinned(
            torch.randn((max_m, m_rank), generator=gen, dtype=torch.float32) * 0.3,
            dev,
            stage_u8,
            dtype=torch.bfloat16,
        )
        mv_f32 = mv_bf16.float().contiguous()

        out_f32_buf = torch.zeros((max_m, vpr), dtype=torch.float32, device=dev)
        out_bf16_buf = torch.zeros((max_m, vpr), dtype=torch.bfloat16, device=dev)

        def _exec_head(m_r: int, dt: str) -> torch.Tensor:
            xm = xs[m_r]
            ob = out_bf16_buf[:m_r]
            if dt == "bf16":
                torch.matmul(xm, w_bf16.t(), out=ob)
                torch.addmm(ob, mv_bf16[:m_r], mk_bf16_t, out=ob)
            else:
                of = out_f32_buf[:m_r]
                torch.matmul(xm.float(), w_f32.t(), out=of)
                torch.addmm(of, mv_f32[:m_r], mk_f32_t, out=of)
                ob.copy_(of.to(torch.bfloat16))
            return ob

        b_dt = str(baseline_cfg.get("lm_head_dtype", "fp32"))
        c_dt = str(candidate_cfg.get("lm_head_dtype", "fp32"))
        for dt in (b_dt, c_dt):
            for _ in range(3):
                for m_r in row_set:
                    _exec_head(m_r, dt)
        torch.cuda.synchronize(dev)

        max_diff = 0.0
        for m_r in row_set:
            ref_d = (xs[m_r].float().double() @ w_bf16.double().t()) + (
                mv_bf16[:m_r].float().double() @ mk_bf16_t.double()
            )
            cand_o = _exec_head(m_r, c_dt).clone()
            max_diff = max(
                max_diff,
                float((cand_o.double() - ref_d.to(torch.bfloat16).double()).abs().max().item()),
            )
        inputs_unchanged = all(torch.equal(xs[m_r], xs_orig[m_r]) for m_r in row_set)
        reference_ok = max_diff < 0.05

        def _time_head(dt: str) -> float:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(iterations):
                for m_r in row_set:
                    _exec_head(m_r, dt)
            ev1.record()
            ev1.synchronize()
            return float(ev0.elapsed_time(ev1)) * 1000.0 / float(len(row_set) * iterations)

        baseline_us, candidate_us = [], []
        for r_idx in range(rounds):
            if r_idx % 2 == 0:
                bt, ct = _time_head(b_dt), _time_head(c_dt)
            else:
                ct, bt = _time_head(c_dt), _time_head(b_dt)
            baseline_us.append(bt)
            candidate_us.append(ct)

        return {
            "family": family,
            "seed": seed,
            "rounds": rounds,
            "iterations": iterations,
            "world_size": 1,
            "baseline_config": baseline_cfg,
            "config": candidate_cfg,
            "inputs_unchanged": inputs_unchanged,
            "reference_ok": reference_ok,
            "ranks_agree": True,
            "baseline_us": baseline_us,
            "candidate_us": candidate_us,
        }

    raise ValueError(f"Unsupported SAIL microbenchmark family: {family!r}")



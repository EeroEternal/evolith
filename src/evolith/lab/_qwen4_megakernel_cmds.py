"""CLI command runners (`prepare`, `observe`, `micro`, `abba`) for `qwen4_megakernel_worker`."""

from __future__ import annotations

import argparse
import glob
import gzip
import importlib
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from typing import Any


def _worker_mod() -> Any:
    """Resolve the active worker module whether imported as package or executed as `__main__`."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "get_sm120_ext"):
        return main_mod
    mod_name = (
        f"{__package__}.qwen4_megakernel_worker" if __package__ else "qwen4_megakernel_worker"
    )
    return importlib.import_module(mod_name)


def cmd_prepare() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable inside container.")
    cap = torch.cuda.get_device_capability(0)
    if cap[0] != 12:
        raise RuntimeError(f"Expected SM120 Blackwell GPU, got capability {cap}.")
    t0 = time.perf_counter()
    _ = _worker_mod().get_sm120_ext()
    compile_s = time.perf_counter() - t0
    props = torch.cuda.get_device_properties(0)
    _worker_mod().emit_json(
        {
            "gpu": props.name,
            "capability": list(cap),
            "multi_processor_count": props.multi_processor_count,
            "total_memory_mib": int(props.total_memory // (1024 * 1024)),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "compile_seconds": round(compile_s, 3),
        }
    )


def cmd_observe(args: argparse.Namespace) -> None:
    import sglang as sgl

    policy = json.loads(args.policy_json)
    with _worker_mod().IsolatedWorkerIPC("obs") as ipc:
        shm_path = ipc.shm_path
        prof_dir = ipc.prof_dir
        _worker_mod().write_control_arm(shm_path, 0, reset_counters=True)
        os.environ["SGLANG_TORCH_PROFILER_DIR"] = prof_dir
        _worker_mod().setup_sitecustomize_env(policy, policy, shm_path, site_dir=ipc.site_dir)
        model_view = _worker_mod().prepare_ro_model_view(dst=ipc.model_view_dir)

        llm = sgl.Engine(
            model_path=model_view,
            quantization="modelopt_fp4",
            tp_size=1,
            mem_fraction_static=0.84,
            disable_radix_cache=True,
            disable_prefill_cuda_graph=True,
            cuda_graph_bs_decode=[1, 2],
            trust_remote_code=True,
            log_level="error",
        )
        try:
            for _ in range(3):
                llm.flush_cache()
                llm.generate(args.prompt, {"temperature": 0.0, "max_new_tokens": 8})

            llm.flush_cache()
            for old in glob.glob(f"{prof_dir}/*"):
                os.remove(old)
            llm.start_profile()
            t1 = time.perf_counter()
            llm.generate(args.prompt, {"temperature": 0.0, "max_new_tokens": 1})
            dt1 = time.perf_counter() - t1
            llm.stop_profile()
            time.sleep(1.5)
            traces_1 = sorted(
                glob.glob(f"{prof_dir}/*.trace.json.gz") + glob.glob(f"{prof_dir}/*.json")
            )
            data_1 = None
            if traces_1:
                op1 = gzip.open if traces_1[0].endswith(".gz") else open
                with op1(traces_1[0], "rt") as f1:
                    data_1 = json.load(f1)
                for old in glob.glob(f"{prof_dir}/*"):
                    os.remove(old)

            llm.flush_cache()
            _worker_mod().write_control_arm(shm_path, 0, reset_counters=True)
            llm.start_profile()
            t_obs = time.perf_counter()
            out = llm.generate(
                args.prompt, {"temperature": 0.0, "max_new_tokens": args.observe_tokens}
            )
            dt_obs = time.perf_counter() - t_obs
            llm.stop_profile()
            time.sleep(2.0)
            counters = _worker_mod().sync_and_read_counters(shm_path, llm, args.prompt)
        finally:
            llm.shutdown()

        traces = sorted(glob.glob(f"{prof_dir}/*.trace.json.gz") + glob.glob(f"{prof_dir}/*.json"))
        if not traces:
            raise RuntimeError("Profiler produced no trace JSON.")
        opener = gzip.open if traces[0].endswith(".gz") else open
        with opener(traces[0], "rt") as fn:
            data = json.load(fn)

    moe_is_stock = policy.get("moe_backend", "stock_cutlass") == "stock_cutlass"

    def _accumulate_trace(tr_obj: dict | None):
        f_us: dict[str, float] = defaultdict(float)
        f_calls: dict[str, int] = defaultdict(int)
        k_us: dict[str, float] = defaultdict(float)
        k_calls: dict[str, int] = defaultdict(int)
        if tr_obj is None:
            return f_us, f_calls, k_us, k_calls
        events = tr_obj.get("traceEvents", [])
        successors = _worker_mod().kernel_successors(events)
        for i, ev in enumerate(events):
            if ev.get("cat") == "kernel":
                kname = str(ev.get("name", "unknown"))
                dur = float(ev.get("dur", 0.0))
                fam = _worker_mod().classify_kernel_family(
                    kname, dur_us=dur, moe_is_stock=moe_is_stock, next_kernel=successors.get(i, "")
                )
                f_us[fam] += dur
                f_calls[fam] += 1
                k_us[kname] += dur
                k_calls[kname] += 1
        return f_us, f_calls, k_us, k_calls

    fam_us_1, fam_calls_1, top_k_1, count_1 = _accumulate_trace(data_1)
    fam_us_n, fam_calls_n, top_k_n, count_n = _accumulate_trace(data)

    fam_us: dict[str, float] = {}
    fam_calls: dict[str, int] = {}
    for fk, val_n in fam_us_n.items():
        diff_us = max(0.0, val_n - fam_us_1.get(fk, 0.0))
        if diff_us > 0.0:
            fam_us[fk] = diff_us
            fam_calls[fk] = max(0, fam_calls_n[fk] - fam_calls_1.get(fk, 0))
    top_kernels: dict[str, float] = {}
    for kn, val_n in top_k_n.items():
        diff_k = max(0.0, val_n - top_k_1.get(kn, 0.0))
        if diff_k > 0.0:
            top_kernels[kn] = diff_k

    if sum(fam_us.values()) <= 0.0:
        fam_us, fam_calls, top_kernels = fam_us_n, fam_calls_n, top_k_n

    total_us = sum(fam_us.values())
    if total_us <= 0:
        raise RuntimeError("Observed zero CUDA kernel duration.")

    supported_set = {
        "moe_sublayer",
        "hyperconnection",
        "gdn_wide_inproj",
        "attn_gated_outproj",
        "qsa_index_proj",
    }
    unsupported_reasons = {
        "lm_head_projection": "LM head inferred from softcap adjacency or GEMV duration, no model hook",
        "greedy_argmax": "ATen argmax reduction on the greedy decode path, no sampler hook",
        "gdn_recurrence_conv": "Triton GDN recurrence/Conv1D has no candidate megakernel family yet",
        "qsa_sparse_attn_indexer": "TileLang/FlashInfer QSA sparse attention & indexer outside current action space",
        "ple_ngram_lookup": "Layer-2 N-gram PLE lookup outside current action space",
        "other_runtime_ops": "Sampling, copies, and runtime bookkeeping outside L1 kernel space",
    }
    families = []
    for fname, us in sorted(fam_us.items(), key=lambda kv: -kv[1]):
        sup = fname in supported_set
        families.append(
            {
                "name": fname,
                "supported": sup,
                "calls": fam_calls[fname],
                "total_us": round(us, 3),
                "share": round(us / total_us, 6),
                "reason": None if sup else unsupported_reasons.get(fname, "Unsupported family"),
            }
        )

    decode_steps = max(1, args.observe_tokens - 1)
    tok_s = decode_steps / max(1e-6, dt_obs - dt1)
    _worker_mod().emit_json(
        {
            "scope": "single-GPU TP=1 pure-decode differential CUDA kernel profile ((N-tok - 1-tok) CUDA graph)",
            "policy": policy,
            "dispatch_counters": counters,
            "observe_tokens": args.observe_tokens,
            "approx_decode_tok_s": round(tok_s, 2),
            "total_kernel_us": round(total_us, 3),
            "families": families,
            "kernel_deltas": [
                {
                    "name": k,
                    "total_us": round(v, 3),
                    "calls": max(0, count_n[k] - count_1.get(k, 0)),
                }
                for k, v in sorted(top_kernels.items(), key=lambda kv: -kv[1])
            ],
            "top_kernels": [
                {"name": k[:120], "total_us": round(v, 3), "share": round(v / total_us, 5)}
                for k, v in sorted(top_kernels.items(), key=lambda kv: -kv[1])[:15]
            ],
            "text_preview": out.get("text", "")[:160],
        }
    )


def cmd_micro(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from flashinfer import NVFP44Over6Config, SfLayout, nvfp4_quantize
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine
    from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
    from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
        grouped_gemma_rmsnorm,
    )

    inc = json.loads(args.incumbent_json)
    cand = json.loads(args.candidate_json)
    ext = _worker_mod().get_sm120_ext()
    torch.manual_seed(args.seed)
    s = torch.cuda.Stream()
    dummy_cnt = torch.zeros((1,), device="cuda", dtype=torch.int32)

    if args.family == "hyperconnection":
        nlayers = 64  # 64 * 8.45 MB = 541 MB > L2 cache (DRAM-cold!)
        block_out = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 0.4
        residual = torch.randn((1, 8192), device="cuda", dtype=torch.bfloat16) * 0.4
        normed_res = grouped_gemma_rmsnorm(
            residual, torch.zeros(8192, device="cuda", dtype=torch.bfloat16), 2048, 1e-6
        )
        snap = (
            block_out.view(torch.uint8).cpu().numpy().tobytes(),
            residual.view(torch.uint8).cpu().numpy().tobytes(),
            normed_res.view(torch.uint8).cpu().numpy().tobytes(),
        )
        w_inj = [
            torch.randn((4, 8192), device="cuda", dtype=torch.bfloat16) * 0.05
            for _ in range(nlayers)
        ]
        w_nrm = [
            torch.randn((8192,), device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(nlayers)
        ]
        w_dwn = [
            torch.randn((256, 8192), device="cuda", dtype=torch.bfloat16) * 0.05
            for _ in range(nlayers)
        ]
        w_up = [
            torch.randn((8192, 256), device="cuda", dtype=torch.bfloat16) * 0.05
            for _ in range(nlayers)
        ]

        comb_b = torch.empty_like(residual)
        norm_b = torch.empty_like(residual)
        mix_b = torch.empty_like(block_out)
        ws_gp = torch.empty((32,), device="cuda", dtype=torch.float32)
        ws_act = torch.empty((256,), device="cuda", dtype=torch.bfloat16)
        epochs = torch.zeros((256,), device="cuda", dtype=torch.int32)
        bars = torch.zeros((3,), device="cuda", dtype=torch.int32)
        epochs_2b = torch.zeros((256,), device="cuda", dtype=torch.int32)
        bars_2b = torch.zeros((2,), device="cuda", dtype=torch.int32)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            hbk = pol_dict.get("hc_backend", "stock_3kernel")
            if hbk in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
                ext.run_hc_2bar(
                    block_out,
                    residual,
                    normed_res,
                    w_inj[l_idx],
                    w_nrm[l_idx],
                    w_dwn[l_idx],
                    w_up[l_idx],
                    comb_b,
                    norm_b,
                    mix_b,
                    ws_act,
                    epochs_2b,
                    bars_2b,
                    1e-6,
                    True,
                    dummy_cnt,
                    hbk == "sm120_hc_2bar_shared_mix",
                )
                return mix_b
            if hbk == "sm120_hc_fused_persistent":
                ext.run_hc_fused(
                    block_out,
                    residual,
                    normed_res,
                    w_inj[l_idx],
                    w_nrm[l_idx],
                    w_dwn[l_idx],
                    w_up[l_idx],
                    comb_b,
                    norm_b,
                    mix_b,
                    ws_gp,
                    ws_act,
                    epochs,
                    bars,
                    1e-6,
                    True,
                    dummy_cnt,
                )
                return mix_b
            c_t = hc_combine(block_out, residual, normed_res, w_inj[l_idx], 4, 2048)
            n_t = grouped_gemma_rmsnorm(c_t, w_nrm[l_idx], 2048, 1e-6)
            return fused_hc_mix(n_t, w_dwn[l_idx], w_up[l_idx], 4, 2048)

        # Independent FP64 reference check on layer 0
        bo64 = block_out.double().reshape(2048)
        r64 = residual.double().reshape(4, 2048)
        nr64 = normed_res.double().reshape(8192)
        gates64 = 2.0 / (1.0 + torch.exp(-(w_inj[0].double() @ nr64) / 4.0))
        comb64 = r64 + gates64[:, None] * bo64[None, :]
        var64 = (comb64 * comb64).mean(dim=-1, keepdim=True)
        nrm64 = (comb64 * torch.rsqrt(var64 + 1e-6)).reshape(8192) * (1.0 + w_nrm[0].double())
        h64 = (w_dwn[0].double() @ nrm64) / 4.0
        act64 = h64 * torch.sigmoid(h64)
        ug64 = torch.sigmoid(w_up[0].double() @ act64).reshape(4, 2048)
        ref64 = (ug64 * nrm64.reshape(4, 2048)).mean(dim=0)

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        immutable_ok = (
            block_out.view(torch.uint8).cpu().numpy().tobytes() == snap[0]
            and residual.view(torch.uint8).cpu().numpy().tobytes() == snap[1]
            and normed_res.view(torch.uint8).cpu().numpy().tobytes() == snap[2]
        )
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = _worker_mod().compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )

    elif args.family == "moe_sublayer":
        nlayers = 16  # 16 * 450 MB = 7.2 GB > L2 cache (matches 40-layer DRAM-cold decode!)
        E, H, inter_dim, TopK = 256, 2048, 512, 8
        xm = torch.randn((1, H), device="cuda", dtype=torch.bfloat16) * 0.5
        snap_x = xm.view(torch.uint8).cpu().numpy().tobytes()
        cfg46 = NVFP44Over6Config(e4m3_max=448, err_mode="MSE", err_use_fast_math=True)
        g1_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)
        g2_t = torch.tensor(1.0, device="cuda", dtype=torch.float32)

        moe_layers = []
        w31_bf_0, w2_bf_0 = None, None
        for l_idx in range(nlayers):
            wr = torch.randn((E, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w_sh_gu = torch.randn((2 * inter_dim, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w_sh_d = torch.randn((H, inter_dim), device="cuda", dtype=torch.bfloat16) * 0.05
            w_sh_sc = torch.randn((1, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w31_bf = torch.randn((E, 2 * inter_dim, H), device="cuda", dtype=torch.bfloat16) * 0.05
            w2_bf = torch.randn((E, H, inter_dim), device="cuda", dtype=torch.bfloat16) * 0.05
            if l_idx == 0:
                w31_bf_0, w2_bf_0 = w31_bf, w2_bf
            q1_l, s1_l, a1_l, q2_l, s2_l, a2_l = [], [], [], [], [], []
            for e in range(E):
                ws2_1 = w31_bf[e].abs().amax().float() / (448.0 * 6.0)
                fq1, fs1 = nvfp4_quantize(
                    w31_bf[e],
                    1.0 / ws2_1,
                    sfLayout=SfLayout.layout_128x4,
                    backend="cute-dsl",
                    nvfp4_4over6=cfg46,
                )
                q1_l.append(fq1.reshape(2 * inter_dim, H // 2))
                s1_l.append(fs1.view(torch.uint8))
                a1_l.append(ws2_1.item())
                ws2_2 = w2_bf[e].abs().amax().float() / (448.0 * 6.0)
                fq2, fs2 = nvfp4_quantize(
                    w2_bf[e],
                    1.0 / ws2_2,
                    sfLayout=SfLayout.layout_128x4,
                    backend="cute-dsl",
                    nvfp4_4over6=cfg46,
                )
                q2_l.append(fq2.reshape(H, inter_dim // 2))
                s2_l.append(fs2.view(torch.uint8))
                a2_l.append(ws2_2.item())
            moe_layers.append(
                (
                    wr,
                    w_sh_gu,
                    w_sh_d,
                    w_sh_sc,
                    torch.stack(q1_l, 0),
                    torch.stack(s1_l, 0),
                    torch.tensor(a1_l, device="cuda", dtype=torch.float32),
                    torch.stack(q2_l, 0),
                    torch.stack(s2_l, 0),
                    torch.tensor(a2_l, device="cuda", dtype=torch.float32),
                )
            )

        cand_out = torch.empty_like(xm)
        ws_rl = torch.empty((256,), device="cuda", dtype=torch.float32)
        ws_shi = torch.empty((512,), device="cuda", dtype=torch.bfloat16)
        ws_shs = torch.empty((1,), device="cuda", dtype=torch.float32)
        ws_xq = torch.empty((256,), device="cuda", dtype=torch.int32)
        ws_xs = torch.empty((128,), device="cuda", dtype=torch.uint8)
        ws_z = torch.empty((512,), device="cuda", dtype=torch.int32)
        ws_zsf = torch.empty((256,), device="cuda", dtype=torch.uint8)
        epochs = torch.zeros((128,), device="cuda", dtype=torch.int32)
        bars = torch.zeros((2,), device="cuda", dtype=torch.int32)
        epochs_asym = torch.zeros((152,), device="cuda", dtype=torch.int32)
        bars_asym = torch.zeros((2,), device="cuda", dtype=torch.int32)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            wr, w_sh_gu, w_sh_d, w_sh_sc, w13_q, w13_s, a1_t, w2_q, w2_s, a2_t = moe_layers[l_idx]
            mbk = pol_dict.get("moe_backend", "stock_cutlass")
            if mbk in ("sm120_megamoe_asymmetric", "sm120_megamoe_packed"):
                ext.run_megamoe_asymmetric(
                    xm,
                    wr,
                    w_sh_gu,
                    w_sh_d,
                    w_sh_sc.squeeze(0),
                    w13_q.view(torch.uint8),
                    w13_s.view(torch.uint8).reshape(-1),
                    a1_t,
                    g1_t.reshape(1),
                    w2_q.view(torch.uint8),
                    w2_s.view(torch.uint8).reshape(-1),
                    a2_t,
                    g2_t.reshape(1),
                    cand_out,
                    ws_rl,
                    ws_shi,
                    ws_shs,
                    ws_xq,
                    ws_xs,
                    ws_z,
                    ws_zsf,
                    epochs_asym,
                    bars_asym,
                    dummy_cnt,
                    mbk == "sm120_megamoe_packed",
                )
                return cand_out
            if mbk == "sm120_megamoe_persistent":
                ext.run_megamoe(
                    xm,
                    wr,
                    w_sh_gu,
                    w_sh_d,
                    w_sh_sc.squeeze(0),
                    w13_q.view(torch.uint8),
                    w13_s.view(torch.uint8).reshape(-1),
                    a1_t,
                    g1_t.reshape(1),
                    w2_q.view(torch.uint8),
                    w2_s.view(torch.uint8).reshape(-1),
                    a2_t,
                    g2_t.reshape(1),
                    cand_out,
                    ws_rl,
                    ws_shi,
                    ws_shs,
                    ws_xq,
                    ws_xs,
                    ws_z,
                    ws_zsf,
                    epochs,
                    bars,
                    dummy_cnt,
                )
                return cand_out
            rl = F.linear(xm, wr)
            pr = torch.softmax(rl.float(), dim=-1)
            tw, ti = torch.topk(pr, TopK, dim=-1)
            tw = tw / tw.sum(dim=-1, keepdim=True)
            ro = torch.empty_like(xm)
            cutlass_fused_moe(
                output=ro,
                input=xm,
                token_selected_experts=ti.to(torch.int32),
                token_final_scales=tw,
                fc1_expert_weights=w13_q.view(torch.long),
                fc2_expert_weights=w2_q.view(torch.long),
                output_dtype=torch.bfloat16,
                quant_scales=[
                    g1_t,
                    w13_s.view(torch.int32),
                    a1_t,
                    g2_t,
                    w2_s.view(torch.int32),
                    a2_t,
                ],
                activation_type=ActivationType.Swiglu,
            )
            gu = F.linear(xm, w_sh_gu)
            shi = (F.silu(gu[:, :inter_dim].float()) * gu[:, inter_dim:].float()).to(torch.bfloat16)
            sho = F.linear(shi, w_sh_d)
            shg = torch.sigmoid(F.linear(xm, w_sh_sc))
            return ro + (shg * sho).to(torch.bfloat16)

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        # FP64 unquantized reference vs NVFP4 stock & candidate
        wr0, w_sh_gu0, w_sh_d0, w_sh_sc0 = moe_layers[0][:4]
        x64 = xm.double().reshape(H)
        pr64 = torch.softmax(wr0.double() @ x64, dim=-1)
        tw64, ti64 = torch.topk(pr64, TopK)
        tw64 = tw64 / tw64.sum()
        ro64 = torch.zeros(H, device="cuda", dtype=torch.float64)
        assert w31_bf_0 is not None and w2_bf_0 is not None
        for slot in range(TopK):
            eid = int(ti64[slot].item())
            u64 = w31_bf_0[eid, :inter_dim].double() @ x64
            g64 = w31_bf_0[eid, inter_dim:].double() @ x64
            ro64 += tw64[slot] * (w2_bf_0[eid].double() @ (F.silu(g64) * u64))
        sh_g64 = w_sh_gu0[:inter_dim].double() @ x64
        sh_u64 = w_sh_gu0[inter_dim:].double() @ x64
        sh_o64 = w_sh_d0.double() @ (F.silu(sh_g64) * sh_u64)
        ref64 = ro64 + torch.sigmoid(w_sh_sc0.double().reshape(H) @ x64) * sh_o64

        immutable_ok = xm.view(torch.uint8).cpu().numpy().tobytes() == snap_x
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = _worker_mod().compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )

    elif args.family == "gdn_wide_inproj":
        # Checkpoint widths: GDN QKV + Z + B + A, QSA query + key + value.
        # Both 16-layer weight sets exceed L2 on the supported SM120 devices.
        nlayers = 16
        qsa_only = "sm120_gemv_cg_qsa" in (
            inc.get("wide_gemv_backend"),
            cand.get("wide_gemv_backend"),
        )
        width = 8192 + 512 + 512 if qsa_only else 8192 + 4096 + 32 + 32
        modes = _worker_mod().QSA_GEMV_MODES if qsa_only else _worker_mod().GDN_GEMV_MODES
        xg = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 0.4
        snap_xg = xg.view(torch.uint8).cpu().numpy().tobytes()
        wg_list = [
            torch.randn((width, 2048), device="cuda", dtype=torch.bfloat16) * 0.05
            for _ in range(nlayers)
        ]

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            bk = pol_dict.get("wide_gemv_backend", "stock_cublas")
            if bk in modes:
                return ext.run_gemv_k2048(xg, wg_list[l_idx], modes[bk], dummy_cnt)
            return F.linear(xg, wg_list[l_idx])

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        ref64 = wg_list[0].double() @ xg.double().reshape(2048)
        immutable_ok = xg.view(torch.uint8).cpu().numpy().tobytes() == snap_xg
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = _worker_mod().compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )

    elif args.family == "attn_gated_outproj":
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from sglang.srt.models.qwen3_5 import RMSNormGated

        nlayers = 40  # 30 GDN + 10 QSA = 671 MB > L2 cache (exact 40-layer hybrid decode mix!)
        x_heads = torch.randn((32, 128), device="cuda", dtype=torch.bfloat16) * 0.5
        z_heads = torch.randn((32, 128), device="cuda", dtype=torch.bfloat16) * 0.5
        x_qsa = x_heads.reshape(1, 4096).clone()
        z_qsa = z_heads.reshape(1, 4096).clone()
        snap_go = (
            x_heads.view(torch.uint8).cpu().numpy().tobytes(),
            z_heads.view(torch.uint8).cpu().numpy().tobytes(),
            x_qsa.view(torch.uint8).cpu().numpy().tobytes(),
            z_qsa.view(torch.uint8).cpu().numpy().tobytes(),
        )
        norm_mods = []
        for _ in range(nlayers):
            nm = RMSNormGated(
                128,
                eps=1e-6,
                group_size=None,
                norm_before_gate=True,
                dtype=torch.bfloat16,
                activation="sigmoid",
            ).cuda()
            nm.requires_grad_(False)
            nm.weight.copy_(torch.randn(128, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0)
            norm_mods.append(nm)
        w_outs = [
            torch.randn((2048, 4096), device="cuda", dtype=torch.bfloat16) * 0.05
            for _ in range(nlayers)
        ]
        out_go = torch.empty((1, 2048), device="cuda", dtype=torch.bfloat16)
        qsa_work = torch.empty_like(x_qsa)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            obk = pol_dict.get("gated_outproj_backend", "stock_separate")
            is_qsa_layer = (l_idx % 4) == 3  # 3:1 GDN:QSA hybrid ratio in Qwen4-35B-A3B
            if obk in _worker_mod().GATED_OUTPROJ_MODES:
                ext.run_gated_outproj(
                    x_qsa if is_qsa_layer else x_heads,
                    z_qsa if is_qsa_layer else z_heads,
                    norm_mods[l_idx].weight,
                    w_outs[l_idx],
                    out_go,
                    1e-6,
                    2 if is_qsa_layer else 0,
                    dummy_cnt,
                    _worker_mod().GATED_OUTPROJ_MODES[obk],
                )
                return out_go
            if is_qsa_layer:
                qsa_work.copy_(x_qsa)
                y_q = fused_sigmoid_mul(qsa_work, z_qsa, inplace=True)
                return F.linear(y_q, w_outs[l_idx])
            return F.linear(norm_mods[l_idx](x_heads, z_heads).reshape(1, 4096), w_outs[l_idx])

        out_inc_gdn = run_arm(inc, 0).clone()
        out_cnd_gdn = run_arm(cand, 0).clone()
        out_inc_qsa = run_arm(inc, 3).clone()
        out_cnd_qsa = run_arm(cand, 3).clone()
        torch.cuda.synchronize()

        xh64 = x_heads.double()
        zh64 = z_heads.double()
        rstd64 = torch.rsqrt((xh64 * xh64).mean(dim=-1, keepdim=True) + 1e-6)
        y_gdn64 = (xh64 * rstd64 * norm_mods[0].weight.double()[None, :]) * torch.sigmoid(zh64)
        ref_gdn64 = w_outs[0].double() @ y_gdn64.reshape(4096)
        ref_qsa64 = w_outs[3].double() @ (
            x_qsa.double().reshape(4096) * torch.sigmoid(z_qsa.double().reshape(4096))
        )

        immutable_ok = (
            x_heads.view(torch.uint8).cpu().numpy().tobytes() == snap_go[0]
            and z_heads.view(torch.uint8).cpu().numpy().tobytes() == snap_go[1]
            and x_qsa.view(torch.uint8).cpu().numpy().tobytes() == snap_go[2]
            and z_qsa.view(torch.uint8).cpu().numpy().tobytes() == snap_go[3]
        )
        finite_ok = bool(
            torch.isfinite(out_cnd_gdn).all().item() and torch.isfinite(out_cnd_qsa).all().item()
        )
        acc_gdn = _worker_mod().compute_micro_accuracy_metrics(
            out_cnd_gdn.double().reshape(-1).cpu().numpy(),
            out_inc_gdn.double().reshape(-1).cpu().numpy(),
            ref_gdn64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )
        acc_qsa = _worker_mod().compute_micro_accuracy_metrics(
            out_cnd_qsa.double().reshape(-1).cpu().numpy(),
            out_inc_qsa.double().reshape(-1).cpu().numpy(),
            ref_qsa64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )
        # Keep worst-case error / norm deviation across both GDN and QSA sub-contracts
        r_gdn = float(acc_gdn["norm_ratio_vs_fp64"])
        r_qsa = float(acc_qsa["norm_ratio_vs_fp64"])
        worst_norm_ratio = r_gdn if abs(r_gdn - 1.0) >= abs(r_qsa - 1.0) else r_qsa
        acc_metrics = {
            "correct": bool(acc_gdn["correct"]) and bool(acc_qsa["correct"]),
            "immutable_preserved": bool(immutable_ok),
            "finite": bool(acc_gdn["finite"]) and bool(acc_qsa["finite"]),
            "max_abs_vs_incumbent": max(
                float(acc_gdn["max_abs_vs_incumbent"]), float(acc_qsa["max_abs_vs_incumbent"])
            ),
            "rel_l2_vs_incumbent": max(
                float(acc_gdn["rel_l2_vs_incumbent"]), float(acc_qsa["rel_l2_vs_incumbent"])
            ),
            "cos_vs_incumbent": min(
                float(acc_gdn["cos_vs_incumbent"]), float(acc_qsa["cos_vs_incumbent"])
            ),
            "max_abs_vs_fp64": max(
                float(acc_gdn["max_abs_vs_fp64"]), float(acc_qsa["max_abs_vs_fp64"])
            ),
            "rel_l2_vs_fp64": max(
                float(acc_gdn["rel_l2_vs_fp64"]), float(acc_qsa["rel_l2_vs_fp64"])
            ),
            "norm_ratio_vs_fp64": worst_norm_ratio,
            "cos_vs_fp64": min(float(acc_gdn["cos_vs_fp64"]), float(acc_qsa["cos_vs_fp64"])),
        }

    elif args.family == "qsa_index_proj":
        nlayers = 64  # 64 * 2.62 MB = 168 MB > L2 cache (DRAM-cold!)
        xi = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16) * 0.4
        snap_xi = xi.view(torch.uint8).cpu().numpy().tobytes()
        wq_list = [
            torch.randn((640, 2048), device="cuda", dtype=torch.bfloat16) * 0.05
            for _ in range(nlayers)
        ]
        out_qi = torch.empty((1, 640), device="cuda", dtype=torch.bfloat16)

        def run_arm(pol_dict: dict, l_idx: int) -> torch.Tensor:
            if pol_dict.get("qsa_index_backend", "stock_cublas") == "sm120_qsa_index_gemv":
                ext.run_qsa_index_gemv(xi, wq_list[l_idx], out_qi, dummy_cnt)
                return out_qi
            return F.linear(xi, wq_list[l_idx])

        out_inc = run_arm(inc, 0).clone()
        out_cnd = run_arm(cand, 0).clone()
        torch.cuda.synchronize()
        ref64 = wq_list[0].double() @ xi.double().reshape(2048)
        immutable_ok = xi.view(torch.uint8).cpu().numpy().tobytes() == snap_xi
        finite_ok = bool(torch.isfinite(out_cnd).all().item())
        acc_metrics = _worker_mod().compute_micro_accuracy_metrics(
            out_cnd.double().reshape(-1).cpu().numpy(),
            out_inc.double().reshape(-1).cpu().numpy(),
            ref64.double().reshape(-1).cpu().numpy(),
            family=args.family,
            immutable_ok=immutable_ok,
            finite_ok=finite_ok,
        )
    else:
        raise ValueError(f"Unsupported microbenchmark family: {args.family}")

    # Warm up both arms on stream `s` before CUDA Graph capture
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = run_arm(inc, 0)
            _ = run_arm(cand, 0)
    torch.cuda.current_stream().wait_stream(s)

    g_inc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_inc, stream=s):
        for l_idx in range(nlayers):
            _ = run_arm(inc, l_idx)

    g_cnd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_cnd, stream=s):
        for l_idx in range(nlayers):
            _ = run_arm(cand, l_idx)

    for _ in range(5):
        g_inc.replay()
        g_cnd.replay()
    torch.cuda.synchronize()

    inc_samples: list[float] = []
    cnd_samples: list[float] = []
    for rnd in range(args.rounds):
        ev_a0, ev_a1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev_b0, ev_b1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        if rnd % 2 == 0:
            ev_a0.record()
            for _ in range(args.iterations):
                g_inc.replay()
            ev_a1.record()
            ev_b0.record()
            for _ in range(args.iterations):
                g_cnd.replay()
            ev_b1.record()
            torch.cuda.synchronize()
            inc_samples.append(ev_a0.elapsed_time(ev_a1) * 1000.0 / (args.iterations * nlayers))
            cnd_samples.append(ev_b0.elapsed_time(ev_b1) * 1000.0 / (args.iterations * nlayers))
        else:
            ev_b0.record()
            for _ in range(args.iterations):
                g_cnd.replay()
            ev_b1.record()
            ev_a0.record()
            for _ in range(args.iterations):
                g_inc.replay()
            ev_a1.record()
            torch.cuda.synchronize()
            cnd_samples.append(ev_b0.elapsed_time(ev_b1) * 1000.0 / (args.iterations * nlayers))
            inc_samples.append(ev_a0.elapsed_time(ev_a1) * 1000.0 / (args.iterations * nlayers))

    _worker_mod().emit_json(
        {
            "family": args.family,
            "seed": args.seed,
            **acc_metrics,
            "incumbent_us": [round(v, 4) for v in inc_samples],
            "candidate_us": [round(v, 4) for v in cnd_samples],
        }
    )


def cmd_abba(args: argparse.Namespace) -> None:

    import sglang as sgl

    inc = json.loads(args.incumbent_json)
    cand = json.loads(args.candidate_json)
    with _worker_mod().IsolatedWorkerIPC("abba") as ipc:
        shm_path = ipc.shm_path
        _worker_mod().write_control_arm(shm_path, 0, reset_counters=True)
        _worker_mod().setup_sitecustomize_env(inc, cand, shm_path, site_dir=ipc.site_dir)
        model_view = _worker_mod().prepare_ro_model_view(dst=ipc.model_view_dir)

        llm = sgl.Engine(
            model_path=model_view,
            quantization="modelopt_fp4",
            tp_size=1,
            mem_fraction_static=0.84,
            disable_radix_cache=True,
            disable_prefill_cuda_graph=True,
            cuda_graph_bs_decode=[1],
            trust_remote_code=True,
            log_level="error",
        )
        tokenizer = llm.tokenizer_manager.tokenizer
        prompt_ids = tokenizer.encode(args.prompt)

        def run_one_arm(arm: int) -> dict:
            # 1. Switch arm & trigger untimed decode CUDA Graph recapture on frozen weights
            _worker_mod().write_control_arm(shm_path, arm, reset_counters=True)
            llm.flush_cache()
            _ = llm.generate(
                input_ids=prompt_ids, sampling_params={"temperature": 0.0, "max_new_tokens": 4}
            )

            # 2. Measure 1-token prefill latency
            llm.flush_cache()
            t0 = time.perf_counter()
            _ = llm.generate(
                input_ids=prompt_ids, sampling_params={"temperature": 0.0, "max_new_tokens": 1}
            )
            t_prefill = time.perf_counter() - t0

            # 3. Measure full N-token deterministic greedy generation & record dispatch counts
            _worker_mod().write_control_arm(shm_path, arm, reset_counters=True)
            llm.flush_cache()
            t1 = time.perf_counter()
            out = llm.generate(
                input_ids=prompt_ids,
                sampling_params={"temperature": 0.0, "max_new_tokens": args.decode_tokens},
            )
            t_full = time.perf_counter() - t1
            counters = _worker_mod().sync_and_read_counters(shm_path, llm, prompt_ids)
            out_ids = out.get("output_ids")
            if not out_ids:
                out_ids = tokenizer.encode(out.get("text", ""), add_special_tokens=False)
            decode_s = max(1e-6, t_full - t_prefill)
            return {
                "prefill_s": round(t_prefill, 6),
                "total_s": round(t_full, 6),
                "decode_s": round(decode_s, 6),
                "decode_us": round(decode_s * 1e6, 2),
                "decode_tok_s": round((args.decode_tokens - 1) / decode_s, 2),
                "token_ids": list(out_ids),
                "text": out.get("text", ""),
                "counters": counters,
            }

        pairs_log: list[dict] = []
        inc_us: list[float] = []
        cnd_us: list[float] = []
        inc_tok_s: list[float] = []
        cnd_tok_s: list[float] = []
        last_cnd_counters: dict = {}

        try:
            for pair_idx in range(args.pairs):
                order = "AB" if pair_idx % 2 == 0 else "BA"
                if order == "AB":
                    res_inc = run_one_arm(0)
                    res_cnd = run_one_arm(1)
                else:
                    res_cnd = run_one_arm(1)
                    res_inc = run_one_arm(0)
                inc_us.append(res_inc["decode_us"])
                cnd_us.append(res_cnd["decode_us"])
                inc_tok_s.append(res_inc["decode_tok_s"])
                cnd_tok_s.append(res_cnd["decode_tok_s"])
                last_cnd_counters = res_cnd["counters"]
                pairs_log.append(
                    {
                        "pair": pair_idx,
                        "order": order,
                        "incumbent_decode_s": res_inc["decode_s"],
                        "candidate_decode_s": res_cnd["decode_s"],
                        "incumbent_tok_s": res_inc["decode_tok_s"],
                        "candidate_tok_s": res_cnd["decode_tok_s"],
                        "tokens_match": res_inc["token_ids"] == res_cnd["token_ids"],
                        "incumbent_token_ids": res_inc["token_ids"],
                        "candidate_token_ids": res_cnd["token_ids"],
                        "incumbent_counters": res_inc["counters"],
                        "candidate_counters": res_cnd["counters"],
                        "incumbent_text": res_inc["text"],
                        "candidate_text": res_cnd["text"],
                    }
                )
        finally:
            llm.shutdown()

    baseline_ids = pairs_log[0]["incumbent_token_ids"]
    all_identical = all(
        p["incumbent_token_ids"] == baseline_ids and p["candidate_token_ids"] == baseline_ids
        for p in pairs_log
    )
    _worker_mod().emit_json(
        {
            "incumbent_policy": inc,
            "candidate_policy": cand,
            "decode_tokens": args.decode_tokens,
            "pairs_count": args.pairs,
            "tokens_identical": all_identical,
            "incumbent_decode_us": inc_us,
            "candidate_decode_us": cnd_us,
            "incumbent_median_tok_s": round(statistics.median(inc_tok_s), 2),
            "candidate_median_tok_s": round(statistics.median(cnd_tok_s), 2),
            "candidate_dispatch_counts": last_cnd_counters,
            "sample_text": pairs_log[0].get("candidate_text", "") if pairs_log else "",
            "pairs": pairs_log,
        }
    )

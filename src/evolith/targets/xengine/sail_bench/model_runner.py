from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _parse_applied_sail_from_log(log_text: str) -> dict | None:
    m = re.search(
        r"sail=(\w+)\(ar=(\d+)x(\d+),os=(\d+),pccl=(\d+),moe_gemv<=(\d+)@(\d+),"
        r"bm=(\d+)w(\d+):(\w+),attn=(\w+),mhc=(\d+)r(\d+),"
        r"qkv=(\w+),ei=(\w+),head=(\w+)\)",
        log_text,
    )
    if not m:
        return None
    out = {
        "backend": m.group(1),
        "ar_blocks": int(m.group(2)),
        "ar_threads": int(m.group(3)),
        "ar_oneshot_max_bytes": int(m.group(4)),
        "ar_pccl_min_bytes": int(m.group(5)),
        "ar_fuse_mhc_post": 0,
        "moe_gemv_max_rows": int(m.group(6)),
        "moe_gemv_threads": int(m.group(7)),
        "moe_block_m": int(m.group(8)),
        "moe_num_warps": int(m.group(9)),
        "moe_prefill_backend": m.group(10),
        "moe_router_mode": "fp32",
        "sparse_attn_backend": m.group(11),
        "mhc_split_k": int(m.group(12)),
        "mhc_fused_max_rows": int(m.group(13)),
        "mhc_backend": "legacy_2pass",
        "qkv_fusion_mode": m.group(14),
        "engram_indexer_backend": m.group(15),
        "lm_head_dtype": m.group(16),
        "longctx_graphs": 0,
        "ar_algo": "flat",
    }
    m4 = re.search(r"sail_v4=\(fmp=(\d+),rtr=(\w+),mhc_bk=(\w+)\)", log_text)
    if m4:
        out["ar_fuse_mhc_post"] = int(m4.group(1))
        out["moe_router_mode"] = m4.group(2)
        out["mhc_backend"] = m4.group(3)
    m5 = re.search(r"sail_v5=\(lcg=(\d+)(?:,ar_algo=(\w+))?\)", log_text)
    if m5:
        out["longctx_graphs"] = int(m5.group(1))
        if m5.group(2) is not None:
            out["ar_algo"] = m5.group(2)
    return out


def _run_xengine_model(args: argparse.Namespace) -> dict:
    policy_cfg = json.loads(args.policy)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    policy_path = work_dir / "sail_policy.json"
    policy_path.write_text(json.dumps(policy_cfg, indent=2) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env["XENGINE_BACKEND"] = "sail"
    env["XENGINE_SAIL_POLICY_PATH"] = str(policy_path)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
    env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
    env["TORCH_NCCL_ENABLE_MONITORING"] = "0"
    env["NCCL_SOCKET_IFNAME"] = "lo"
    env["PCCL_SOCKET_IFNAME"] = "lo"
    if getattr(args, "max_model_len", None) is not None:
        env["XENGINE_MAX_MODEL_LEN"] = str(args.max_model_len)
    obs_prefix = work_dir / "obs"
    if args.observe:
        env["XENGINE_SAIL_OBSERVE_PATH"] = str(obs_prefix)
    else:
        env.pop("XENGINE_SAIL_OBSERVE_PATH", None)

    metrics_path = work_dir / "bench_metrics.json"
    py_bin = sys.executable
    cmd = [
        args.xengine_bin,
        "--world-size",
        "8",
        "--python",
        py_bin,
        "--worker-root",
        args.worker_root,
        "--model-dir",
        args.model_dir,
        "--prompt-ids",
        args.prompt_ids,
        "--max-new-tokens",
        str(args.decode_tokens),
        "--bench-tiers",
        args.bench_tier,
        "--warmup-prompts",
        str(args.warmup_prompts),
        "--repeats",
        "1",
        "--metrics-output",
        str(metrics_path),
        "--ready-timeout-secs",
        "600",
        "--step-timeout-secs",
        "300",
        "--heartbeat-timeout-ms",
        "30000",
    ]
    if getattr(args, "max_pages_per_seq", None) is not None:
        cmd.extend(["--max-pages-per-seq", str(args.max_pages_per_seq)])
    if getattr(args, "max_step_tokens", None) is not None:
        cmd.extend(["--max-step-tokens", str(args.max_step_tokens)])
    if getattr(args, "max_prefill_chunk", None) is not None:
        cmd.extend(["--max-prefill-chunk", str(args.max_prefill_chunk)])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    combined_log = proc.stdout + "\n" + proc.stderr
    (work_dir / "xengine.log").write_text(combined_log, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"xengine full-model run exited {proc.returncode}: {combined_log[-1500:]}"
        )

    gen_match = re.search(r"GENERATED_IDS=\[([0-9,\s-]*)\]", proc.stdout)
    if not gen_match:
        raise ValueError("Missing GENERATED_IDS in xengine output")
    raw_ids = gen_match.group(1).strip()
    tokens = [int(x.strip()) for x in raw_ids.split(",") if x.strip()] if raw_ids else []

    applied = _parse_applied_sail_from_log(combined_log)
    bench = json.loads(metrics_path.read_text(encoding="utf-8"))
    tier0 = bench["tiers"][0]
    out_tok_s = float(tier0["output_throughput_tok_s"])
    total_tok_s = float(tier0["total_throughput_tok_s"])
    mean_tpot_ms = float(tier0["mean_tpot_ms"])
    # Prefer xengine's monotonic Rust wall_time_ms (`0.001 ms = 1 us` precision)
    if "wall_time_ms" in tier0 and float(tier0["wall_time_ms"]) > 0.0:
        tier_wall_us = float(tier0["wall_time_ms"]) * 1000.0
    else:
        tier_out_tokens = int(tier0["num_prompts"]) * int(tier0["output_len"])
        tier_wall_us = (tier_out_tokens / out_tok_s) * 1.0e6 if out_tok_s > 0 else 0.0

    out_payload: dict = {
        "applied_policy": applied,
        "tokens": tokens,
        "tier_wall_us": tier_wall_us,
        "output_throughput_tok_s": out_tok_s,
        "total_throughput_tok_s": total_tok_s,
        "mean_tpot_ms": mean_tpot_ms,
        "median_ttft_ms": float(tier0["median_ttft_ms"]),
    }

    if args.observe:
        agg: dict[str, dict] = {}
        rank_files = [Path(f"{obs_prefix}.rank{r}.json") for r in range(8)]
        if not all(p.is_file() for p in rank_files):
            raise ValueError("Missing per-rank XENGINE_SAIL_OBSERVE_PATH JSON outputs")
        for _r_idx, rf in enumerate(rank_files):
            rdata = json.loads(rf.read_text(encoding="utf-8"))
            for fam, fstats in rdata.get("families", {}).items():
                slot = agg.setdefault(
                    fam,
                    {
                        "name": fam,
                        "calls_per_rank": int(fstats["calls"]),
                        "rank_estimated_us": [],
                    },
                )
                slot["rank_estimated_us"].append(float(fstats["estimated_total_us"]))
        total_mean_us = 0.0
        families_list: list[dict] = []
        supported_names = {
            "sparse_attn_tp8",
            "icn_allreduce",
            "mxfp4_moe_decode",
            "mxfp4_moe_prefill",
            "mhc_mixes",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "lm_head",
        }
        gap_reasons = {
            "attn_qkv_o_proj": (
                "Vendor acBLAS dense BF16 Q/KV/O LoRA projections have no parameterized policy family"
            ),
            "engram_compressor_indexer": (
                "Stateless Engram lookup and MLA Compressor/Indexer kernels have no parameterized policy family"
            ),
        }
        for fam, slot in sorted(agg.items()):
            mean_est = sum(slot["rank_estimated_us"]) / len(slot["rank_estimated_us"])
            total_mean_us += mean_est
            is_sup = fam in supported_names
            families_list.append(
                {
                    "name": fam,
                    "supported": is_sup,
                    "calls_per_rank": slot["calls_per_rank"],
                    "estimated_total_us": round(mean_est, 3),
                    "reason": (
                        None
                        if is_sup
                        else gap_reasons.get(
                            fam,
                            "Stateless Engram/Indexer/mHC kernels have no parameterized policy family yet",
                        )
                    ),
                }
            )
        for item in families_list:
            item["share"] = (
                round(item["estimated_total_us"] / total_mean_us, 6)
                if total_mean_us > 0.0
                else 0.0
            )
        out_payload["observation"] = {
            "total_estimated_us": round(total_mean_us, 3),
            "families": families_list,
        }

    return out_payload



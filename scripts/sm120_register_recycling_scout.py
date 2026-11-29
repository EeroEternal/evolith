#!/usr/bin/env python3
"""Phase 0 & Post-Change SM120 Register-Wall + AB/BA Scout Probe (~30s on idle SM120 GPU).

Collects:
1. Paired interleaved `AB/BA` CUDA-event latency comparisons between incumbent and
   proposed register-recycling / fused-preprocessing successors (excluding synthetic
   fallbacks per `AGENTS.md`).
2. Strict separation between `LOSSLESS` (`sm120_fmha_fp8_ragged_prefill`) and
   `CALIBRATED_LOSSY` (`nvfp4_attention_sm120`) precision tracks, including
   `LossyQualityGateSpec` cosine similarity and mean-absolute-error checks.

Usage inside the offline SM120 container:
    python3 scripts/sm120_register_recycling_scout.py --output results/phase0_sm120_scout.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any


def _paired_abba_median_us(fn_a, fn_b, *, warmup: int = 8, pairs: int = 15) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    samples_a: list[float] = []
    samples_b: list[float] = []
    for i in range(pairs):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)
        ev3 = torch.cuda.Event(enable_timing=True)
        if i % 2 == 0:
            ev0.record()
            fn_a()
            ev1.record()
            ev2.record()
            fn_b()
            ev3.record()
            torch.cuda.synchronize()
            samples_a.append(ev0.elapsed_time(ev1) * 1000.0)
            samples_b.append(ev2.elapsed_time(ev3) * 1000.0)
        else:
            ev0.record()
            fn_b()
            ev1.record()
            ev2.record()
            fn_a()
            ev3.record()
            torch.cuda.synchronize()
            samples_b.append(ev0.elapsed_time(ev1) * 1000.0)
            samples_a.append(ev2.elapsed_time(ev3) * 1000.0)

    med_a = statistics.median(samples_a)
    med_b = statistics.median(samples_b)
    mean_b = statistics.mean(samples_b)
    cv_b = (statistics.pstdev(samples_b) / mean_b) if mean_b > 0.0 else 0.0
    return {
        "incumbent_median_us": round(med_a, 3),
        "candidate_median_us": round(med_b, 3),
        "candidate_cv": round(cv_b, 5),
        "speedup_incumbent_over_candidate": round(med_a / med_b, 5) if med_b > 0.0 else 0.0,
    }


def run_scout(output_path: Path) -> dict[str, Any]:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch with CUDA is required to run the live SM120 scout probe (no CPU/synthetic fallback)."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable; refusing synthetic fallback per AGENTS.md.")

    dev = torch.device("cuda", 0)
    cc = torch.cuda.get_device_capability(dev)
    props = torch.cuda.get_device_properties(dev)
    if cc[0] != 12:
        raise RuntimeError(f"Expected SM120/SM121 Blackwell RTX GPU, got sm_{cc[0]}{cc[1]}.")

    report: dict[str, Any] = {
        "timestamp_unix": time.time(),
        "device": {
            "name": props.name,
            "arch": f"sm_{cc[0]}{cc[1]}",
            "multi_processor_count": props.multi_processor_count,
            "regs_per_multiprocessor": getattr(props, "regs_per_multiprocessor", 65536),
            "max_shared_memory_per_multiprocessor": getattr(
                props,
                "shared_memory_per_multiprocessor",
                getattr(props, "max_shared_memory_per_multiprocessor", 0),
            ),
            "total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
        },
        "tracks": {
            "lossless_sm120_fp8_fmha": [],
            "calibrated_lossy_nvfp4_attention": [],
        },
    }

    # Track 1: Incumbent (score_recycling=False) vs Candidate (score_recycling=True)
    try:
        from flashinfer.attention.cute_dsl.sm120_fmha import sm120_fmha_fp8_ragged_prefill

        for head_dim, h_q, h_kv in ((128, 16, 4), (256, 16, 2)):
            for seq_len in (1024, 4096, 8192, 16384):
                torch.manual_seed(42)
                q = torch.randn((seq_len, h_q, head_dim), device=dev, dtype=torch.bfloat16).to(
                    torch.float8_e4m3fn
                )
                k = torch.randn((seq_len, h_kv, head_dim), device=dev, dtype=torch.bfloat16).to(
                    torch.float8_e4m3fn
                )
                v = torch.randn((seq_len, h_kv, head_dim), device=dev, dtype=torch.bfloat16).to(
                    torch.float8_e4m3fn
                )
                o_inc = torch.empty((seq_len, h_q, head_dim), device=dev, dtype=torch.bfloat16)
                o_cand = torch.empty((seq_len, h_q, head_dim), device=dev, dtype=torch.bfloat16)
                cu = torch.tensor([0, seq_len], device=dev, dtype=torch.int32)
                scale = 1.0 / math.sqrt(head_dim)

                def _run_incumbent() -> None:
                    os.environ["PRIMS_FMHA_DISABLE_SCORE_RECYCLING"] = "1"
                    sm120_fmha_fp8_ragged_prefill(
                        q, k, v, o_inc, cu, cu, max_seqlen_q=seq_len, is_causal=True, sm_scale=scale
                    )

                def _run_candidate() -> None:
                    os.environ["PRIMS_FMHA_DISABLE_SCORE_RECYCLING"] = "0"
                    sm120_fmha_fp8_ragged_prefill(
                        q, k, v, o_cand, cu, cu, max_seqlen_q=seq_len, is_causal=True, sm_scale=scale
                    )

                _run_incumbent()
                _run_candidate()
                torch.cuda.synchronize()
                max_abs_diff = (o_cand.float() - o_inc.float()).abs().max().item()

                stats = _paired_abba_median_us(_run_incumbent, _run_candidate, warmup=5, pairs=12)
                os.environ.pop("PRIMS_FMHA_DISABLE_SCORE_RECYCLING", None)
                report["tracks"]["lossless_sm120_fp8_fmha"].append(
                    {
                        "precision_track": "lossless",
                        "head_dim": head_dim,
                        "h_q": h_q,
                        "h_kv": h_kv,
                        "seq_len": seq_len,
                        "max_abs_diff_vs_incumbent": round(max_abs_diff, 6),
                        **stats,
                    }
                )
    except Exception as exc:
        os.environ.pop("PRIMS_FMHA_DISABLE_SCORE_RECYCLING", None)
        report["tracks"]["lossless_sm120_fp8_fmha_error"] = str(exc)

    # Track 3: SM120 NVFP4 Attention (legacy preprocessing vs fused preprocessing + BF16 SDPA)
    try:
        import flashinfer

        for seq_len in (1024, 4096, 8192):
            torch.manual_seed(42)
            q = torch.randn((1, 16, seq_len, 128), device=dev, dtype=torch.bfloat16)
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            sm_scale = 128**-0.5

            os.environ["FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS"] = "0"
            q_fp4, k_fp4, v_fp4_t, q_sc, k_sc, v_sc_t, qk_corr = (
                flashinfer.nvfp4_attention_sm120_quantize_qkv(q, k, v, per_block_mean=True)
            )
            out_nvfp4 = flashinfer.nvfp4_attention_sm120_fwd(
                q_fp4,
                k_fp4,
                v_fp4_t,
                q_sc,
                k_sc,
                v_sc_t,
                qk_corr,
                sm_scale=sm_scale,
                causal=True,
                return_lse=False,
            )
            ref_bf16 = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize()
            cos_sim = F.cosine_similarity(
                out_nvfp4.float().reshape(1, -1), ref_bf16.float().reshape(1, -1)
            ).item()
            mean_abs_err = (out_nvfp4.float() - ref_bf16.float()).abs().mean().item()

            def _run_legacy_e2e() -> None:
                os.environ["FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS"] = "1"
                qf, kf, vf, qs, ks, vs, corr = flashinfer.nvfp4_attention_sm120_quantize_qkv(
                    q, k, v, per_block_mean=True
                )
                flashinfer.nvfp4_attention_sm120_fwd(
                    qf, kf, vf, qs, ks, vs, corr, sm_scale=sm_scale, causal=True, return_lse=False
                )

            def _run_fused_e2e() -> None:
                os.environ["FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS"] = "0"
                qf, kf, vf, qs, ks, vs, corr = flashinfer.nvfp4_attention_sm120_quantize_qkv(
                    q, k, v, per_block_mean=True
                )
                flashinfer.nvfp4_attention_sm120_fwd(
                    qf, kf, vf, qs, ks, vs, corr, sm_scale=sm_scale, causal=True, return_lse=False
                )

            def _run_kernel_only() -> None:
                flashinfer.nvfp4_attention_sm120_fwd(
                    q_fp4,
                    k_fp4,
                    v_fp4_t,
                    q_sc,
                    k_sc,
                    v_sc_t,
                    qk_corr,
                    sm_scale=sm_scale,
                    causal=True,
                    return_lse=False,
                )

            def _run_sdpa_bf16() -> None:
                F.scaled_dot_product_attention(q, k, v, is_causal=True)

            legacy_vs_fused = _paired_abba_median_us(
                _run_legacy_e2e, _run_fused_e2e, warmup=5, pairs=12
            )
            bf16_vs_fused = _paired_abba_median_us(
                _run_sdpa_bf16, _run_fused_e2e, warmup=5, pairs=12
            )
            fused_vs_kernel = _paired_abba_median_us(
                _run_fused_e2e, _run_kernel_only, warmup=5, pairs=12
            )
            os.environ.pop("FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS", None)

            report["tracks"]["calibrated_lossy_nvfp4_attention"].append(
                {
                    "precision_track": "calibrated_lossy",
                    "seq_len": seq_len,
                    "head_dim": 128,
                    "bf16_sdpa_median_us": bf16_vs_fused["incumbent_median_us"],
                    "nvfp4_legacy_e2e_median_us": legacy_vs_fused["incumbent_median_us"],
                    "nvfp4_fused_e2e_median_us": legacy_vs_fused["candidate_median_us"],
                    "nvfp4_kernel_only_median_us": fused_vs_kernel["candidate_median_us"],
                    "fused_preprocess_overhead_us": round(
                        fused_vs_kernel["incumbent_median_us"]
                        - fused_vs_kernel["candidate_median_us"],
                        3,
                    ),
                    "speedup_fused_over_legacy_e2e": legacy_vs_fused[
                        "speedup_incumbent_over_candidate"
                    ],
                    "speedup_fused_e2e_over_bf16": bf16_vs_fused[
                        "speedup_incumbent_over_candidate"
                    ],
                    "lossy_quality": {
                        "cosine_similarity_vs_bf16": round(cos_sim, 6),
                        "mean_abs_err_vs_bf16": round(mean_abs_err, 6),
                    },
                }
            )
    except Exception as exc:
        os.environ.pop("FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS", None)
        report["tracks"]["calibrated_lossy_nvfp4_attention_error"] = str(exc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/phase0_sm120_scout.json"),
        help="Output JSON path for live SM120 scout telemetry.",
    )
    args = parser.parse_args()
    try:
        rep = run_scout(args.output)
    except RuntimeError as exc:
        print(f"[SM120 Scout Skipped/Blocked] {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

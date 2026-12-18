#!/usr/bin/env python3
"""Evaluate Week-3 alternating ABABAB cold validation against the frozen stall gate.

Loads ``src/evolith/xengine/contracts/issue51_preregistered_gates.json`` (SHA-256
verified), runs ``evaluate_stall_gate`` over the 3 incumbent + 3 candidate
holdout rounds, and reports startup vs replay stage cost share & GPU-hour
efficiency (EeroEternal/evolith#51 Week 3).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _read_round_summary(arm_dir: Path, trace_stem: str) -> dict:
    raw = json.loads((arm_dir / f"{trace_stem}.r1.json").read_text(encoding="utf-8"))
    startup = json.loads(
        (arm_dir / "remote-stage-timings-startup.json").read_text(encoding="utf-8")
    )
    return {
        "raw": raw,
        "load_and_capture_s": float(startup.get("load_and_capture_s", 0.0)),
        "replay_s": float((raw.get("summary") or {}).get("duration_s", 0.0)),
        "output_tok_s": float((raw.get("summary") or {}).get("output_tok_s", 0.0)),
        "by_class": (raw.get("summary") or {}).get("by_class") or {},
        "trace_sha256": raw.get("trace_sha256", ""),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evolith-src", required=True)
    ap.add_argument("--contract", required=True)
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--trace-stem", default="holdout_mix_100k_p10_s120")
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.evolith_src)
    from evolith.xengine.stall_gate import (
        evaluate_stall_gate,
        load_preregistered_contract,
    )

    stall_spec, _, _ = load_preregistered_contract(Path(args.contract))
    root = Path(args.results_root)
    inc_dirs = [root / f"w3_A{i}_incumbent" for i in (1, 2, 3)]
    cand_dirs = [root / f"w3_B{i}_candidate" for i in (1, 2, 3)]

    inc_data = [_read_round_summary(d, args.trace_stem) for d in inc_dirs]
    cand_data = [_read_round_summary(d, args.trace_stem) for d in cand_dirs]

    decision = evaluate_stall_gate(
        [x["raw"] for x in inc_data],
        [x["raw"] for x in cand_data],
        stall_spec,
    )

    all_runs = inc_data + cand_data
    total_startup_s = sum(x["load_and_capture_s"] for x in all_runs)
    total_replay_s = sum(x["replay_s"] for x in all_runs)
    total_wall_s = total_startup_s + total_replay_s
    total_gpu_hours = (total_wall_s / 3600.0) * args.world_size

    def _arm_stats(items: list[dict]) -> dict:
        longs = [x["by_class"].get("long", {}) for x in items]
        shorts = [x["by_class"].get("short", {}) for x in items]
        return {
            "output_tok_s_per_round": [round(x["output_tok_s"], 1) for x in items],
            "output_tok_s_mean": round(sum(x["output_tok_s"] for x in items) / len(items), 1),
            "long_ttft_p50_s_per_round": [round(l.get("ttft_ms_p50", 0) / 1000, 2) for l in longs],
            "long_ttft_p95_s_per_round": [round(l.get("ttft_ms_p95", 0) / 1000, 2) for l in longs],
            "short_ttft_p50_s_per_round": [round(s.get("ttft_ms_p50", 0) / 1000, 2) for s in shorts],
            "short_stalled_ge1000ms_per_round": [
                int(s.get("requests_with_gap_ge_1000ms", 0)) for s in shorts
            ],
            "short_p99_gap_ms_per_round": [round(s.get("gap_ms_p99", 0), 1) for s in shorts],
        }

    report = {
        "trace_stem": args.trace_stem,
        "trace_sha256_all_equal": len({x["trace_sha256"] for x in all_runs}) == 1,
        "trace_sha256": all_runs[0]["trace_sha256"],
        "stall_gate_decision": decision.model_dump(),
        "incumbent_rounds": _arm_stats(inc_data),
        "candidate_rounds": _arm_stats(cand_data),
        "stage_cost_summary": {
            "runs": len(all_runs),
            "world_size": args.world_size,
            "total_load_and_capture_s": round(total_startup_s, 1),
            "total_replay_s": round(total_replay_s, 1),
            "total_wall_s": round(total_wall_s, 1),
            "load_and_capture_share": round(total_startup_s / total_wall_s, 4)
            if total_wall_s > 0
            else 0.0,
            "total_gpu_hours": round(total_gpu_hours, 4),
            "valid_verifications_completed": 1,
            "valid_verifications_per_gpu_hour": round(1.0 / total_gpu_hours, 4)
            if total_gpu_hours > 0
            else None,
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if decision.promotable else 1


if __name__ == "__main__":
    raise SystemExit(main())

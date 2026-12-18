#!/usr/bin/env python3
"""Verify P0 joint piecewise policy execution + 3 negative controls on real 8-rank audits.

Runs on the host (or inside any Python env with evolith + xengine_worker on PYTHONPATH)
after collecting:
  1. ``--policy-audit``    base path of ``exec_audit.json`` from the policy-ON 100K run
  2. ``--zero-req-audit``  base path of ``exec_audit.json`` from the policy-ON short-only run
  3. ``--baseline-audit``  base path of ``exec_audit.json`` from the no-policy 100K run
  4. Optional ``--policy-output`` / ``--baseline-output`` greedy JSONs for byte-identity check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xengine-worker", required=True)
    ap.add_argument("--evolith-src", required=True)
    ap.add_argument("--policy-audit", required=True)
    ap.add_argument("--zero-req-audit", required=True)
    ap.add_argument("--baseline-audit", required=True)
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--policy-id", default="evo51-sm120-candidate-mqa-v1")
    ap.add_argument("--policy-output", default="")
    ap.add_argument("--baseline-output", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.xengine_worker)
    sys.path.insert(0, args.evolith_src)

    from xengine_worker.exec_audit import (
        RankCoverageError,
        load_and_merge_rank_audit_reports,
        merge_rank_audit_reports,
    )
    from evolith.xengine.execution_evidence import (
        ExpectedRegimeHit,
        NEGATIVE_CONTROL_BASELINE_ONLY,
        NEGATIVE_CONTROL_MISSING_RANK,
        NEGATIVE_CONTROL_ZERO_TARGET_REQUESTS,
        evaluate_policy_execution_evidence,
    )

    op = "sm120_candidate_mqa"
    expected_regimes = [
        ExpectedRegimeHit(
            op_name=op,
            regime="rule:seq~32768:tok[2049,8192]",
            expected_backend="dense_mqa",
            expect_rule_match=True,
        ),
        ExpectedRegimeHit(
            op_name=op,
            regime="rule:seq~98304:tok[2049,8192]",
            expected_backend="candidate_mqa_v2",
            expect_rule_match=True,
        ),
        ExpectedRegimeHit(
            op_name=op,
            regime="norule:seq<=131072",
            expected_backend="candidate_mqa_v2",
            expect_rule_match=False,
        ),
    ]

    # 1. Positive proof: policy ON + target 100K requests across all 8 ranks
    pos_merged = load_and_merge_rank_audit_reports(
        args.policy_audit, expected_world_size=args.world_size
    )
    pos_verdict = evaluate_policy_execution_evidence(
        pos_merged,
        expected_world_size=args.world_size,
        target_ops=[op],
        expected_policy_id=args.policy_id,
        expected_regimes=expected_regimes,
    )

    # 2. Negative control 1: zero target requests (policy loaded, only short prompts)
    neg_zero_merged = load_and_merge_rank_audit_reports(
        args.zero_req_audit, expected_world_size=args.world_size
    )
    neg_zero_verdict = evaluate_policy_execution_evidence(
        neg_zero_merged,
        expected_world_size=args.world_size,
        target_ops=[op],
        expected_policy_id=args.policy_id,
    )

    # 3. Negative control 2: missing participating rank (drop rank world_size-1)
    rank_reports = [
        json.loads(Path(f"{args.policy_audit}.rank{r}.json").read_text(encoding="utf-8"))
        for r in range(args.world_size - 1)
    ]
    strict_rejected = False
    try:
        merge_rank_audit_reports(rank_reports, expected_world_size=args.world_size)
    except RankCoverageError:
        strict_rejected = True
    partial_merged = merge_rank_audit_reports(
        rank_reports, expected_world_size=args.world_size, allow_partial=True
    )
    neg_missing_verdict = evaluate_policy_execution_evidence(
        partial_merged,
        expected_world_size=args.world_size,
        target_ops=[op],
        expected_policy_id=args.policy_id,
    )

    # 4. Negative control 3: baseline audit only (no policy loaded, real 100K requests)
    neg_base_merged = load_and_merge_rank_audit_reports(
        args.baseline_audit, expected_world_size=args.world_size
    )
    neg_base_verdict = evaluate_policy_execution_evidence(
        neg_base_merged,
        expected_world_size=args.world_size,
        target_ops=[op],
        expected_policy_id=args.policy_id,
    )

    # 5. Optional greedy output alignment check
    greedy_aligned = None
    if args.policy_output and args.baseline_output:
        p_txt = Path(args.policy_output).read_text(encoding="utf-8")
        b_txt = Path(args.baseline_output).read_text(encoding="utf-8")
        greedy_aligned = p_txt == b_txt

    checks = {
        "positive_verified": pos_verdict.verdict == "verified" and pos_verdict.promotable,
        "neg_zero_target_rejected": (
            neg_zero_verdict.verdict == "unverified"
            and not neg_zero_verdict.promotable
            and NEGATIVE_CONTROL_ZERO_TARGET_REQUESTS
            in neg_zero_verdict.negative_controls_triggered
        ),
        "neg_missing_rank_strict_raised": strict_rejected,
        "neg_missing_rank_rejected": (
            neg_missing_verdict.verdict == "unverified"
            and not neg_missing_verdict.promotable
            and NEGATIVE_CONTROL_MISSING_RANK in neg_missing_verdict.negative_controls_triggered
        ),
        "neg_baseline_only_rejected": (
            neg_base_verdict.verdict == "unverified"
            and not neg_base_verdict.promotable
            and NEGATIVE_CONTROL_BASELINE_ONLY in neg_base_verdict.negative_controls_triggered
        ),
        "greedy_output_aligned": greedy_aligned,
    }
    report = {
        "all_passed": all(v is True for v in checks.values() if v is not None),
        "checks": checks,
        "positive": pos_verdict.model_dump(),
        "neg_zero_target": neg_zero_verdict.model_dump(),
        "neg_missing_rank": neg_missing_verdict.model_dump(),
        "neg_baseline_only": neg_base_verdict.model_dump(),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

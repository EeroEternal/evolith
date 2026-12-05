from __future__ import annotations


def occams_razor_gate(
    candidate_score: float,
    baseline_score: float,
    candidate_loc: int,
    target_loc: int = 30,
    loc_penalty_weight: float = 0.008,
    min_margin: float = 0.015,
) -> tuple[bool, float]:
    """HarnessLens complexity-penalized pre-commit gate.

    Accepts iff ``RelativeGain - lambda * max(0, LOC - target_LOC) >= 1 + min_margin``.
    """
    rel_gain = candidate_score / max(1e-6, baseline_score)
    bloat_penalty = loc_penalty_weight * max(0, candidate_loc - target_loc)
    net_ratio = rel_gain - bloat_penalty
    return (net_ratio >= (1.0 + min_margin), round(net_ratio, 4))

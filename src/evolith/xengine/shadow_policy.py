"""Offline paired decisions. Nothing in this module activates an engine policy."""

from __future__ import annotations

import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat

Name = Annotated[str, Field(min_length=1)]
Cost = Annotated[float, Field(ge=0)]


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Portfolio(Inputs):
    engine_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    incumbent: Name
    approved_regimes: dict[Name, list[Name]]
    min_gain: Cost
    se_multiplier: PositiveFloat


class Transition(Inputs):
    switch_seconds: Cost
    cache_recovery_seconds: Cost


class Window(Inputs):
    window_id: Name
    regime: Name
    engine_sha256: str
    horizon_seconds: PositiveFloat
    transitions: dict[Name, Transition]
    slices: list[dict[Name, PositiveFloat]] = Field(min_length=2)


class Holdout(Inputs):
    window_id: Name
    engine_sha256: str
    incumbent: Name
    alternative: Name
    incumbent_goodput: PositiveFloat
    alternative_goodput_including_transition: PositiveFloat
    incumbent_p99_gap_ms: Cost
    alternative_p99_gap_ms: Cost


def decide(portfolio: Portfolio, window: Window) -> dict:
    current = portfolio.incumbent
    if window.engine_sha256 != portfolio.engine_sha256:
        raise ValueError("Engine identity changed")
    if window.regime not in portfolio.approved_regimes.get(current, ()):
        raise ValueError("No approved incumbent for this regime")
    if any(current not in row for row in window.slices):
        raise ValueError("Missing paired incumbent prediction")
    chosen = current
    best = portfolio.min_gain
    scores: dict[str, dict] = {}
    options = set(portfolio.approved_regimes).union(*(row.keys() for row in window.slices))
    for policy in sorted(options - {current}):
        if window.regime not in portfolio.approved_regimes.get(policy, ()):
            scores[policy] = {"reason": "outside_approved_scope"}
            continue
        transition = window.transitions.get(policy)
        if transition is None or any(policy not in row for row in window.slices):
            scores[policy] = {"reason": "missing_cost_or_pair"}
            continue
        cost = transition.switch_seconds + transition.cache_recovery_seconds
        useful = max(0.0, 1 - cost / window.horizon_seconds)
        gains = [useful * row[policy] / row[current] - 1 for row in window.slices]
        mean = fmean(gains)
        se = stdev(gains) / sqrt(len(gains))
        score = mean - portfolio.se_multiplier * se
        scores[policy] = {
            "paired_net_gains": gains,
            "mean": mean,
            "se": se,
            "lower_score": score,
            "transition_seconds": cost,
            "reason": "eligible" if score > portfolio.min_gain else "insufficient_gain",
        }
        if score > best:
            chosen, best = policy, score
    return {
        "window_id": window.window_id,
        "regime": window.regime,
        "incumbent": current,
        "suggestion": chosen,
        "scores": scores,
        "shadow_only": True,
        "counterfactual": "unverified",
    }


def shadow_report(
    portfolio_path: Path, windows_path: Path, holdout_path: Path | None = None
) -> dict:
    spec = portfolio_path.read_bytes()
    data = windows_path.read_bytes()
    portfolio = Portfolio.model_validate_json(spec)
    decisions: dict[str, dict] = {}
    for line in data.splitlines():
        window = Window.model_validate_json(line)
        if window.window_id in decisions:
            raise ValueError("Duplicate prediction window")
        decisions[window.window_id] = decide(portfolio, window)
    if not decisions:
        raise ValueError("No workload windows")
    holdout = holdout_path.read_bytes() if holdout_path else None
    errors: list[float] = []
    wrong = 0
    for line in holdout.splitlines() if holdout is not None else ():
        outcome = Holdout.model_validate_json(line)
        decision = decisions.get(outcome.window_id)
        if (
            not decision
            or outcome.engine_sha256 != portfolio.engine_sha256
            or outcome.incumbent != portfolio.incumbent
            or outcome.alternative == portfolio.incumbent
            or outcome.alternative != decision["suggestion"]
            or decision["counterfactual"] != "unverified"
        ):
            raise ValueError("Unmatched or duplicate paired holdout")
        actual = outcome.alternative_goodput_including_transition / outcome.incumbent_goodput - 1
        forecast = decision["scores"][outcome.alternative]["mean"]
        errors.append(abs(actual - forecast))
        wrong += int(actual <= portfolio.min_gain)
        decision.update(
            counterfactual="paired_observation",
            observed_gain=actual,
            p99_gap_delta_ms=outcome.alternative_p99_gap_ms - outcome.incumbent_p99_gap_ms,
        )
    return {
        "portfolio_sha256": sha256(spec).hexdigest(),
        "windows_sha256": sha256(data).hexdigest(),
        "holdout_sha256": sha256(holdout).hexdigest() if holdout is not None else None,
        "paired_switches": len(errors),
        "mean_absolute_error": fmean(errors) if errors else None,
        "below_margin_fraction": wrong / len(errors) if errors else None,
        "decisions": list(decisions.values()),
    }


def write_shadow_report(output: Path, report: dict) -> None:
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")

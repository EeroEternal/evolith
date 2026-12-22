"""Client-visible streaming stall metrics and a pre-registered promotion gate.

EeroEternal/evolith#51 (P0 XEngine): the historical goodput definition
(``ttft:2000 tpot:50``, mean-TPOT based) lets a candidate pass while its tail
streaming stalls regress. Here the stalled-request ratio and P99 output gap are
*promotion gates*, not report-only fields.

Measurement boundary: everything is computed from client-observed streaming
chunk arrival gaps (``vllm bench serve --save-detailed`` ``itls``). A client
gap is not a device per-token time; with speculative decoding one chunk may
carry several tokens. The gate therefore speaks only about what a user sees.

Thresholds live in a frozen :class:`StallGateSpec` whose canonical SHA-256 is
committed *before* any candidate measurement
(``src/evolith/xengine/contracts/issue51_preregistered_gates.json``). Changing a threshold after
seeing results is a gate relaxation and is rejected by
:func:`verify_stall_gate_contract`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StallGateSpec(BaseModel):
    """Pre-registered stall/tail thresholds and sample floors (frozen)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.stall_gate.v1"] = "evolith.stall_gate.v1"
    # A gap >= stall_gap_ms between consecutive streamed chunks (after the first
    # token) is one client-visible stall.
    stall_gap_ms: float = Field(gt=0.0)
    # Requests with input_tokens <= short_max_input_tokens are "short interactive".
    short_max_input_tokens: int = Field(gt=0)
    # Candidate stalled-short-request ratio may exceed the incumbent's by at most
    # this many absolute percentage points (pooled over all rounds).
    max_stalled_short_ratio_increase_pp: float = Field(ge=0.0)
    # Candidate P99 client gap may exceed the incumbent's by at most this fraction
    # (applied to short-only and to all requests).
    max_p99_itl_regression: float = Field(ge=0.0)
    # Sample floors: below any floor the comparison is insufficient evidence.
    min_rounds_per_arm: int = Field(ge=1)
    min_short_requests_per_round: int = Field(ge=1)
    min_long_requests_per_round: int = Field(ge=0)
    min_short_gaps_per_round: int = Field(ge=1)
    max_failed_requests: int = Field(ge=0)


class HotScreenAgreementSpec(BaseModel):
    """Pre-registered rule for keeping an isolated-replica hot-screen tier (P1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["evolith.hot_screen_agreement.v1"] = (
        "evolith.hot_screen_agreement.v1"
    )
    min_paired_candidates: int = Field(ge=1)
    min_winner_agreement: float = Field(gt=0.0, le=1.0)
    max_correctness_disagreements: int = Field(ge=0)


class StallRoundMetrics(BaseModel):
    completed: int
    failed: int
    short_requests: int
    long_requests: int
    stalled_short_requests: int
    stalled_long_requests: int
    stalled_short_ratio: float
    short_gaps: int
    p99_itl_short_ms: float
    p99_itl_all_ms: float
    max_gap_ms: float
    median_long_ttft_ms: float | None = None


class StallArmSummary(BaseModel):
    rounds: int
    short_requests: int
    long_requests: int
    stalled_short_requests: int
    stalled_short_ratio: float
    p99_itl_short_ms: float
    p99_itl_all_ms: float
    failed: int


class StallGateDecision(BaseModel):
    verdict: Literal["pass", "fail", "insufficient_evidence"]
    promotable: bool
    contract_sha256: str
    incumbent: StallArmSummary | None = None
    candidate: StallArmSummary | None = None
    reasons: list[str] = Field(default_factory=list)


def canonical_contract_sha256(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(dict(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stall_gate_sha256(spec: StallGateSpec) -> str:
    return canonical_contract_sha256(spec.model_dump())


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy default) without a numpy dependency."""
    if not values:
        return 0.0
    data = sorted(float(v) for v in values)
    if len(data) == 1:
        return data[0]
    pos = (len(data) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return data[lo]
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


def _gaps_ms(itls: Iterable[Any]) -> list[float]:
    """vllm bench serve stores ITLs in seconds; convert to ms."""
    return [float(x) * 1000.0 for x in itls if x is not None]


def compute_stall_round(detailed: Mapping[str, Any], spec: StallGateSpec) -> StallRoundMetrics:
    """Compute stall metrics from one ``vllm bench serve --save-detailed`` result."""
    input_lens = list(detailed.get("input_lens") or ())
    itls = list(detailed.get("itls") or ())
    ttfts = list(detailed.get("ttfts") or ())
    errors = list(detailed.get("errors") or ())
    n = len(input_lens)
    if not (len(itls) == n and len(ttfts) == n):
        raise ValueError(
            "detailed result must carry per-request input_lens/itls/ttfts of equal length "
            f"(got {n}/{len(itls)}/{len(ttfts)}); run vllm bench serve with --save-detailed"
        )
    failed = sum(1 for e in errors if e)
    short_gaps: list[float] = []
    all_gaps: list[float] = []
    long_ttfts: list[float] = []
    short_n = long_n = stalled_short = stalled_long = completed = 0
    for i in range(n):
        if i < len(errors) and errors[i]:
            continue
        completed += 1
        gaps = _gaps_ms(itls[i] or ())
        is_short = int(input_lens[i]) <= spec.short_max_input_tokens
        stalled = any(g >= spec.stall_gap_ms for g in gaps)
        all_gaps.extend(gaps)
        if is_short:
            short_n += 1
            short_gaps.extend(gaps)
            stalled_short += int(stalled)
        else:
            long_n += 1
            stalled_long += int(stalled)
            if ttfts[i] is not None:
                long_ttfts.append(float(ttfts[i]) * 1000.0)
    return StallRoundMetrics(
        completed=completed,
        failed=failed,
        short_requests=short_n,
        long_requests=long_n,
        stalled_short_requests=stalled_short,
        stalled_long_requests=stalled_long,
        stalled_short_ratio=(stalled_short / short_n) if short_n else 0.0,
        short_gaps=len(short_gaps),
        p99_itl_short_ms=_percentile(short_gaps, 99.0),
        p99_itl_all_ms=_percentile(all_gaps, 99.0),
        max_gap_ms=max(all_gaps) if all_gaps else 0.0,
        median_long_ttft_ms=_percentile(long_ttfts, 50.0) if long_ttfts else None,
    )


def _summarize(rounds: Sequence[StallRoundMetrics], raw: Sequence[Mapping[str, Any]], spec: StallGateSpec) -> StallArmSummary:
    short_gaps: list[float] = []
    all_gaps: list[float] = []
    for detailed in raw:
        lens = list(detailed.get("input_lens") or ())
        errs = list(detailed.get("errors") or ())
        for i, itl in enumerate(detailed.get("itls") or ()):
            if i < len(errs) and errs[i]:
                continue
            gaps = _gaps_ms(itl or ())
            all_gaps.extend(gaps)
            if int(lens[i]) <= spec.short_max_input_tokens:
                short_gaps.extend(gaps)
    short_n = sum(r.short_requests for r in rounds)
    stalled = sum(r.stalled_short_requests for r in rounds)
    return StallArmSummary(
        rounds=len(rounds),
        short_requests=short_n,
        long_requests=sum(r.long_requests for r in rounds),
        stalled_short_requests=stalled,
        stalled_short_ratio=(stalled / short_n) if short_n else 0.0,
        p99_itl_short_ms=_percentile(short_gaps, 99.0),
        p99_itl_all_ms=_percentile(all_gaps, 99.0),
        failed=sum(r.failed for r in rounds),
    )


def evaluate_stall_gate(
    incumbent_rounds: Sequence[Mapping[str, Any]],
    candidate_rounds: Sequence[Mapping[str, Any]],
    spec: StallGateSpec,
) -> StallGateDecision:
    """Compare candidate vs the current approved incumbent under the frozen spec.

    Pooled P99 and stalled ratios are computed over all rounds of each arm; the
    rounds must come from the same host session with alternating arm order.
    """
    sha = stall_gate_sha256(spec)
    reasons: list[str] = []
    insufficient: list[str] = []
    arms: dict[str, tuple[list[StallRoundMetrics], Sequence[Mapping[str, Any]]]] = {}
    for name, raw in (("incumbent", incumbent_rounds), ("candidate", candidate_rounds)):
        rounds = [compute_stall_round(d, spec) for d in raw]
        arms[name] = (rounds, raw)
        if len(rounds) < spec.min_rounds_per_arm:
            insufficient.append(f"{name}: {len(rounds)} rounds < min {spec.min_rounds_per_arm}")
        for idx, r in enumerate(rounds):
            if r.short_requests < spec.min_short_requests_per_round:
                insufficient.append(
                    f"{name} round {idx}: {r.short_requests} short requests < "
                    f"min {spec.min_short_requests_per_round}"
                )
            if r.long_requests < spec.min_long_requests_per_round:
                insufficient.append(
                    f"{name} round {idx}: {r.long_requests} long requests < "
                    f"min {spec.min_long_requests_per_round}"
                )
            if r.short_gaps < spec.min_short_gaps_per_round:
                insufficient.append(
                    f"{name} round {idx}: {r.short_gaps} short-request gaps < "
                    f"min {spec.min_short_gaps_per_round}"
                )
    inc = _summarize(*arms["incumbent"], spec) if arms["incumbent"][0] else None
    cand = _summarize(*arms["candidate"], spec) if arms["candidate"][0] else None

    if cand is not None and cand.failed > spec.max_failed_requests:
        reasons.append(f"candidate failed requests {cand.failed} > {spec.max_failed_requests}")
    if inc is not None and inc.failed > spec.max_failed_requests:
        insufficient.append(f"incumbent failed requests {inc.failed} > {spec.max_failed_requests}")

    if inc is not None and cand is not None:
        delta_pp = (cand.stalled_short_ratio - inc.stalled_short_ratio) * 100.0
        if delta_pp > spec.max_stalled_short_ratio_increase_pp + 1e-9:
            reasons.append(
                f"stalled short-request ratio {cand.stalled_short_ratio:.4f} vs incumbent "
                f"{inc.stalled_short_ratio:.4f} (+{delta_pp:.2f} pp > "
                f"{spec.max_stalled_short_ratio_increase_pp:.2f} pp)"
            )
        for field in ("p99_itl_short_ms", "p99_itl_all_ms"):
            base = getattr(inc, field)
            new = getattr(cand, field)
            if base > 0.0 and new > base * (1.0 + spec.max_p99_itl_regression) + 1e-9:
                reasons.append(
                    f"{field} {new:.2f} ms vs incumbent {base:.2f} ms "
                    f"(+{(new / base - 1.0) * 100.0:.2f}% > "
                    f"{spec.max_p99_itl_regression * 100.0:.2f}%)"
                )

    if reasons:
        verdict: Literal["pass", "fail", "insufficient_evidence"] = "fail"
    elif insufficient:
        verdict = "insufficient_evidence"
    else:
        verdict = "pass"
    return StallGateDecision(
        verdict=verdict,
        promotable=verdict == "pass",
        contract_sha256=sha,
        incumbent=inc,
        candidate=cand,
        reasons=reasons + insufficient,
    )


def load_preregistered_contract(path: Path) -> tuple[StallGateSpec, HotScreenAgreementSpec, dict[str, Any]]:
    """Load and integrity-check the committed pre-registration contract."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    contract = payload.get("contract")
    sha = str(payload.get("sha256") or "")
    if not isinstance(contract, Mapping) or not sha:
        raise RuntimeError(f"pre-registered contract {path} missing contract/sha256")
    if canonical_contract_sha256(contract) != sha:
        raise RuntimeError(f"pre-registered contract {path} was modified (sha256 mismatch)")
    stall = StallGateSpec.model_validate(contract["stall_gate"])
    hot = HotScreenAgreementSpec.model_validate(contract["hot_screen_agreement"])
    return stall, hot, dict(contract)


def verify_stall_gate_contract(spec: StallGateSpec, contract_path: Path) -> str:
    """Reject any active spec that differs from the committed pre-registration."""
    registered, _, _ = load_preregistered_contract(contract_path)
    if registered != spec:
        raise RuntimeError(
            "active stall gate differs from the pre-registered contract "
            f"({stall_gate_sha256(spec)[:12]} vs {stall_gate_sha256(registered)[:12]}); "
            "post-hoc threshold changes are gate relaxations"
        )
    return stall_gate_sha256(spec)


def evaluate_hot_screen_agreement(
    pairs: Sequence[tuple[bool, bool, bool]],
    spec: HotScreenAgreementSpec,
) -> tuple[Literal["keep", "drop", "insufficient_evidence"], list[str]]:
    """Decide whether the hot-screen tier earns its keep.

    ``pairs`` holds ``(hot_screen_winner, cold_validation_winner,
    correctness_agreed)`` per candidate that went through both tiers.
    """
    reasons: list[str] = []
    disagreements = sum(1 for _, _, ok in pairs if not ok)
    if disagreements > spec.max_correctness_disagreements:
        reasons.append(
            f"{disagreements} correctness disagreements > {spec.max_correctness_disagreements}"
        )
        return "drop", reasons
    if len(pairs) < spec.min_paired_candidates:
        reasons.append(f"{len(pairs)} paired candidates < min {spec.min_paired_candidates}")
        return "insufficient_evidence", reasons
    hot_winners = [cold for hot, cold, _ in pairs if hot]
    if not hot_winners:
        reasons.append("hot screen produced no winners to validate")
        return "insufficient_evidence", reasons
    agreement = sum(1 for c in hot_winners if c) / len(hot_winners)
    if agreement < spec.min_winner_agreement:
        reasons.append(
            f"hot-screen winner agreement {agreement:.3f} < {spec.min_winner_agreement:.3f}"
        )
        return "drop", reasons
    return "keep", reasons

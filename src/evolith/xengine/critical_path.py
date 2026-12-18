"""Per-CTA Critical-Path Attribution and Multi-GPU Clock Alignment (P0-1).

Implements the intra-kernel CTA phase-timestamp critical-path walk described in
uSmith (arXiv:2612.02898, Appendix H) for Evolith's xengine profiling loop:
  1. Aligns per-rank GPU global timers using matched cross-rank collective
     send/receive pairs.
  2. Walks backward from the terminal CTA phase to the root, splitting every
     latency-bound step into:
       - `compute`: active work inside a CTA phase,
       - `producer_wait`: consumer waiting while its producer is still active
         (fix: speed up producer kernel),
       - `handoff_wait`: gap after the producer finished before the consumer
         started (fix: PDL / Lamport tile polling / local fusion / drop barrier).
  3. Compares baseline vs. candidate critical-path maps and validates proposer
     claims (`target_segment`, `expected_cut_us`, `theoretical_floor_us`).

Timer-instrumented traces explain where step time goes; uninstrumented cold-court
measurements always decide promotion.
"""

from __future__ import annotations

from statistics import median
from typing import Any, Literal, Sequence

from pydantic import BaseModel, Field

CriticalSegmentKind = Literal["compute", "producer_wait", "handoff_wait"]


class CTAPhaseKey(BaseModel):
    """Unique identifier for one phase executed by one CTA on one GPU rank."""

    rank: int = Field(ge=0)
    kernel_id: str
    cta_id: int = Field(ge=0)
    phase: str

    def as_tuple(self) -> tuple[int, str, int, str]:
        return (self.rank, self.kernel_id, self.cta_id, self.phase)


class CTAPhaseStamp(BaseModel):
    """GPU global-timer stamp recorded at the start/end of one CTA phase."""

    rank: int = Field(ge=0)
    kernel_id: str
    cta_id: int = Field(ge=0)
    phase: str
    start_ns: float
    end_ns: float
    wait_start_ns: float | None = None
    depends_on: tuple[CTAPhaseKey, ...] = ()

    @property
    def key(self) -> CTAPhaseKey:
        return CTAPhaseKey(
            rank=self.rank,
            kernel_id=self.kernel_id,
            cta_id=self.cta_id,
            phase=self.phase,
        )


class CrossRankLink(BaseModel):
    """Matched cross-GPU send/receive timestamps used to fit inter-rank clock skew."""

    src_rank: int = Field(ge=0)
    dst_rank: int = Field(ge=0)
    send_ns: float
    recv_ns: float
    expected_wire_latency_ns: float = Field(default=0.0, ge=0.0)


class CriticalPathSegment(BaseModel):
    """One attributed segment along the walked CTA critical path."""

    rank: int = Field(ge=0)
    kernel_id: str
    cta_id: int = Field(ge=0)
    phase: str
    kind: CriticalSegmentKind
    duration_us: float = Field(ge=0.0)
    upstream_kernel_id: str | None = None
    recommended_action: str = ""

    @property
    def segment_id(self) -> str:
        return f"{self.kernel_id}:{self.phase}:{self.kind}"


class CTACriticalPathMap(BaseModel):
    """Walked critical-path attribution across CTAs and GPU ranks."""

    step_label: str = "decode_step"
    total_path_us: float = Field(ge=0.0)
    compute_us: float = Field(ge=0.0)
    producer_wait_us: float = Field(ge=0.0)
    handoff_wait_us: float = Field(ge=0.0)
    segments: tuple[CriticalPathSegment, ...] = ()
    rank_clock_offsets_ns: dict[int, float] = Field(default_factory=dict)
    instrumented_note: str = (
        "Diagnostic only: timer writes add overhead; uninstrumented runs decide promotion."
    )

    @property
    def compute_share(self) -> float:
        return (self.compute_us / self.total_path_us) if self.total_path_us > 0.0 else 0.0

    @property
    def producer_wait_share(self) -> float:
        return (self.producer_wait_us / self.total_path_us) if self.total_path_us > 0.0 else 0.0

    @property
    def handoff_wait_share(self) -> float:
        return (self.handoff_wait_us / self.total_path_us) if self.total_path_us > 0.0 else 0.0

    def aggregate_by_kernel(self) -> dict[str, dict[str, float]]:
        """Sum compute, producer_wait, and handoff_wait microseconds per kernel_id."""
        agg: dict[str, dict[str, float]] = {}
        for seg in self.segments:
            bucket = agg.setdefault(
                seg.kernel_id,
                {"compute_us": 0.0, "producer_wait_us": 0.0, "handoff_wait_us": 0.0, "total_us": 0.0},
            )
            bucket[f"{seg.kind}_us"] += seg.duration_us
            bucket["total_us"] += seg.duration_us
        return agg


class CTACriticalPathDiff(BaseModel):
    """Comparison between a promoted candidate's critical path and its baseline."""

    baseline_total_us: float
    candidate_total_us: float
    delta_total_us: float
    delta_compute_us: float
    delta_producer_wait_us: float
    delta_handoff_wait_us: float
    per_kernel_delta_us: dict[str, float] = Field(default_factory=dict)


class ProposalCriticalPathCheck(BaseModel):
    """Deterministic audit of whether a proposal targets a real critical-path segment."""

    valid: bool
    matched_segment_us: float | None = None
    reasons: list[str] = Field(default_factory=list)


def _action_for_kind(kind: CriticalSegmentKind, upstream: str | None) -> str:
    if kind == "compute":
        return "Optimize kernel compute/memory path (tiling, vectorization, SMEM bulk copy)."
    if kind == "producer_wait":
        target = upstream or "upstream producer"
        return f"Speed up producer `{target}` or overlap weight prefetch via PDL."
    target = upstream or "upstream producer"
    return (
        f"Reduce handoff latency from `{target}` via PDL edge, Lamport tile polling, "
        "local fusion, or inlined peer-memory write."
    )


def fit_rank_clock_offsets_ns(
    ranks: Sequence[int],
    links: Sequence[CrossRankLink],
) -> dict[int, float]:
    """Estimate per-rank additive clock offsets (ns) relative to the lowest rank.

    For each matched send/receive pair `(src, dst)` with expected wire latency `L`,
    aligned timestamps satisfy:
        (recv_ns + offset[dst]) - (send_ns + offset[src]) ~= L
    i.e. offset[dst] - offset[src] ~= send_ns + L - recv_ns.
    """
    unique_ranks = sorted(set(ranks) | {lk.src_rank for lk in links} | {lk.dst_rank for lk in links})
    if not unique_ranks:
        return {}
    anchor = unique_ranks[0]
    offsets: dict[int, float] = {anchor: 0.0}
    if not links:
        return {r: 0.0 for r in unique_ranks}

    # Build directed edge constraints (u -> v: offset[v] - offset[u] ~= delta).
    # Keep explicit forward links separate from reverse links so two-way ping-pong
    # pairs can cancel unknown wire latency automatically.
    forward_samples: dict[tuple[int, int], list[float]] = {}
    for lk in links:
        if lk.src_rank == lk.dst_rank:
            continue
        delta = lk.send_ns + lk.expected_wire_latency_ns - lk.recv_ns
        forward_samples.setdefault((lk.src_rank, lk.dst_rank), []).append(delta)

    edge_medians: dict[tuple[int, int], float] = {}
    pairs = {tuple(sorted(pair)) for pair in forward_samples}
    for u, v in sorted(pairs):
        fwd = forward_samples.get((u, v))
        rev = forward_samples.get((v, u))
        if fwd and rev:
            # forward: offset[v] - offset[u] = send_u + L - recv_v
            # reverse: offset[u] - offset[v] = send_v + L - recv_u
            # Averaging (fwd - rev) / 2 cancels any symmetric unmodeled wire latency L.
            delta_uv = 0.5 * (float(median(fwd)) - float(median(rev)))
        elif fwd:
            delta_uv = float(median(fwd))
        else:
            delta_uv = -float(median(rev or [0.0]))
        edge_medians[(u, v)] = delta_uv
        edge_medians[(v, u)] = -delta_uv

    # BFS propagation from anchor using median pairwise deltas.
    queue = [anchor]
    while queue:
        u = queue.pop(0)
        for (src, dst), delta in sorted(edge_medians.items()):
            if src == u and dst not in offsets:
                offsets[dst] = offsets[u] + delta
                queue.append(dst)

    for r in unique_ranks:
        offsets.setdefault(r, 0.0)
    return offsets


def walk_cta_critical_path(
    stamps: Sequence[CTAPhaseStamp],
    *,
    links: Sequence[CrossRankLink] = (),
    step_label: str = "decode_step",
) -> CTACriticalPathMap:
    """Walk the backward CTA critical path and attribute compute vs. producer/handoff waits."""
    if not stamps:
        return CTACriticalPathMap(
            step_label=step_label,
            total_path_us=0.0,
            compute_us=0.0,
            producer_wait_us=0.0,
            handoff_wait_us=0.0,
            segments=(),
            rank_clock_offsets_ns={},
        )

    offsets = fit_rank_clock_offsets_ns([s.rank for s in stamps], links)
    by_key: dict[tuple[int, str, int, str], CTAPhaseStamp] = {}
    aligned_start: dict[tuple[int, str, int, str], float] = {}
    aligned_end: dict[tuple[int, str, int, str], float] = {}
    aligned_wait_start: dict[tuple[int, str, int, str], float | None] = {}

    for s in stamps:
        if s.end_ns < s.start_ns:
            raise ValueError(
                f"CTAPhaseStamp {s.kernel_id}:{s.phase} has end_ns ({s.end_ns}) < start_ns ({s.start_ns})"
            )
        k = s.key.as_tuple()
        off = offsets.get(s.rank, 0.0)
        by_key[k] = s
        aligned_start[k] = s.start_ns + off
        aligned_end[k] = s.end_ns + off
        aligned_wait_start[k] = (s.wait_start_ns + off) if s.wait_start_ns is not None else None

    # Terminal CTA phase is the one finishing latest in aligned time.
    curr_key = max(by_key.keys(), key=lambda k: aligned_end[k])
    visited: set[tuple[int, str, int, str]] = set()
    walked_reversed: list[CriticalPathSegment] = []

    while curr_key not in visited:
        visited.add(curr_key)
        node = by_key[curr_key]
        node_start = aligned_start[curr_key]
        node_end = aligned_end[curr_key]
        compute_ns = max(0.0, node_end - node_start)
        walked_reversed.append(
            CriticalPathSegment(
                rank=node.rank,
                kernel_id=node.kernel_id,
                cta_id=node.cta_id,
                phase=node.phase,
                kind="compute",
                duration_us=round(compute_ns / 1000.0, 4),
                upstream_kernel_id=None,
                recommended_action=_action_for_kind("compute", None),
            )
        )

        # Pick the critical upstream dependency: the dependency finishing latest.
        valid_deps = [dep.as_tuple() for dep in node.depends_on if dep.as_tuple() in by_key]
        if not valid_deps:
            break
        crit_dep_key = max(valid_deps, key=lambda dk: aligned_end[dk])
        dep_node = by_key[crit_dep_key]
        dep_end = aligned_end[crit_dep_key]

        # Split waiting time between producer_wait (while producer is still working)
        # and handoff_wait (after producer finished until consumer started).
        wait_start = aligned_wait_start[curr_key]
        if wait_start is not None and wait_start < dep_end:
            prod_wait_ns = max(0.0, min(dep_end, node_start) - wait_start)
            if prod_wait_ns > 0.0:
                walked_reversed.append(
                    CriticalPathSegment(
                        rank=node.rank,
                        kernel_id=node.kernel_id,
                        cta_id=node.cta_id,
                        phase=node.phase,
                        kind="producer_wait",
                        duration_us=round(prod_wait_ns / 1000.0, 4),
                        upstream_kernel_id=dep_node.kernel_id,
                        recommended_action=_action_for_kind("producer_wait", dep_node.kernel_id),
                    )
                )

        handoff_ns = max(0.0, node_start - dep_end)
        if handoff_ns > 0.0:
            walked_reversed.append(
                CriticalPathSegment(
                    rank=node.rank,
                    kernel_id=node.kernel_id,
                    cta_id=node.cta_id,
                    phase=node.phase,
                    kind="handoff_wait",
                    duration_us=round(handoff_ns / 1000.0, 4),
                    upstream_kernel_id=dep_node.kernel_id,
                    recommended_action=_action_for_kind("handoff_wait", dep_node.kernel_id),
                )
            )

        curr_key = crit_dep_key

    segments = tuple(reversed(walked_reversed))
    compute_us = round(sum(s.duration_us for s in segments if s.kind == "compute"), 4)
    producer_wait_us = round(sum(s.duration_us for s in segments if s.kind == "producer_wait"), 4)
    handoff_wait_us = round(sum(s.duration_us for s in segments if s.kind == "handoff_wait"), 4)
    total_path_us = round(compute_us + producer_wait_us + handoff_wait_us, 4)

    return CTACriticalPathMap(
        step_label=step_label,
        total_path_us=total_path_us,
        compute_us=compute_us,
        producer_wait_us=producer_wait_us,
        handoff_wait_us=handoff_wait_us,
        segments=segments,
        rank_clock_offsets_ns={r: round(v, 3) for r, v in offsets.items()},
    )


def parse_cta_critical_path_payload(payload: dict[str, Any]) -> CTACriticalPathMap:
    """Parse a JSON trace artifact containing CTA stamps and optional cross-rank links."""
    stamps_raw = payload.get("stamps") or []
    links_raw = payload.get("cross_rank_links") or []
    step_label = str(payload.get("step_label") or "decode_step")
    stamps = [CTAPhaseStamp.model_validate(item) for item in stamps_raw]
    links = [CrossRankLink.model_validate(item) for item in links_raw]
    return walk_cta_critical_path(stamps, links=links, step_label=step_label)


def compare_cta_critical_paths(
    baseline: CTACriticalPathMap,
    candidate: CTACriticalPathMap,
) -> CTACriticalPathDiff:
    """Compare two walked CTA critical paths to attribute per-kernel gains/regressions."""
    base_k = baseline.aggregate_by_kernel()
    cand_k = candidate.aggregate_by_kernel()
    all_kernels = sorted(set(base_k) | set(cand_k))
    per_kernel = {
        k: round(cand_k.get(k, {}).get("total_us", 0.0) - base_k.get(k, {}).get("total_us", 0.0), 4)
        for k in all_kernels
    }
    return CTACriticalPathDiff(
        baseline_total_us=baseline.total_path_us,
        candidate_total_us=candidate.total_path_us,
        delta_total_us=round(candidate.total_path_us - baseline.total_path_us, 4),
        delta_compute_us=round(candidate.compute_us - baseline.compute_us, 4),
        delta_producer_wait_us=round(candidate.producer_wait_us - baseline.producer_wait_us, 4),
        delta_handoff_wait_us=round(candidate.handoff_wait_us - baseline.handoff_wait_us, 4),
        per_kernel_delta_us=per_kernel,
    )


def validate_proposal_against_critical_path(
    *,
    target_segment: str,
    expected_cut_us: float | None,
    theoretical_floor_us: float | None,
    cta_map: CTACriticalPathMap,
) -> ProposalCriticalPathCheck:
    """Audit a proposal's claimed critical-path target segment and theoretical lower bound."""
    reasons: list[str] = []
    seg_name = target_segment.strip()
    if not seg_name:
        return ProposalCriticalPathCheck(
            valid=False,
            matched_segment_us=None,
            reasons=["Proposal omitted `target_segment` despite CTA critical-path map being active."],
        )

    matched_us = 0.0
    matched = False
    for seg in cta_map.segments:
        if seg_name in (seg.segment_id, seg.kernel_id, f"{seg.kernel_id}:{seg.phase}"):
            matched = True
            matched_us += seg.duration_us

    if not matched:
        return ProposalCriticalPathCheck(
            valid=False,
            matched_segment_us=None,
            reasons=[
                f"Target segment `{seg_name}` is not on the walked CTA critical path "
                f"(active kernels: {', '.join(sorted({s.kernel_id for s in cta_map.segments}))})."
            ],
        )

    if theoretical_floor_us is not None:
        if theoretical_floor_us < 0.0:
            reasons.append(f"theoretical_floor_us ({theoretical_floor_us}) must be >= 0.")
        elif theoretical_floor_us > matched_us + 1e-6:
            reasons.append(
                f"theoretical_floor_us ({theoretical_floor_us:.2f} us) exceeds current segment "
                f"duration ({matched_us:.2f} us)."
            )

    if expected_cut_us is not None:
        if expected_cut_us <= 0.0:
            reasons.append(f"expected_cut_us ({expected_cut_us}) must be > 0.")
        elif expected_cut_us > matched_us + 1e-6:
            reasons.append(
                f"expected_cut_us ({expected_cut_us:.2f} us) exceeds segment duration "
                f"({matched_us:.2f} us)."
            )
        elif (
            theoretical_floor_us is not None
            and expected_cut_us > (matched_us - theoretical_floor_us) + 1e-6
        ):
            reasons.append(
                f"expected_cut_us ({expected_cut_us:.2f} us) violates theoretical floor "
                f"({matched_us - theoretical_floor_us:.2f} us max cut)."
            )

    return ProposalCriticalPathCheck(
        valid=not reasons,
        matched_segment_us=round(matched_us, 4),
        reasons=reasons,
    )


def format_cta_critical_path_card(
    cta_map: CTACriticalPathMap,
    *,
    diff: CTACriticalPathDiff | None = None,
    top_k: int = 5,
) -> str:
    """Format a compact prompt card summarizing CTA critical-path attribution."""
    lines = [
        f"  - [CTA Critical-Path Attribution] ({cta_map.step_label}, total={cta_map.total_path_us:.1f} us):",
        f"    * Split: compute={cta_map.compute_us:.1f} us ({cta_map.compute_share:.1%}) | "
        f"producer_wait={cta_map.producer_wait_us:.1f} us ({cta_map.producer_wait_share:.1%}) | "
        f"handoff_wait={cta_map.handoff_wait_us:.1f} us ({cta_map.handoff_wait_share:.1%})",
    ]
    if diff is not None:
        lines.append(
            f"    * vs Previous Promoted: total {diff.delta_total_us:+.1f} us "
            f"(compute {diff.delta_compute_us:+.1f}, producer_wait {diff.delta_producer_wait_us:+.1f}, "
            f"handoff_wait {diff.delta_handoff_wait_us:+.1f})"
        )
    ranked = sorted(cta_map.segments, key=lambda s: s.duration_us, reverse=True)[:top_k]
    for seg in ranked:
        lines.append(
            f"    * `{seg.segment_id}` (rank={seg.rank}, cta={seg.cta_id}): "
            f"{seg.duration_us:.1f} us -> {seg.recommended_action}"
        )
    lines.append(
        "    * Proposal contract: name `target_segment`, `expected_cut_us`, and "
        "`theoretical_floor_us` in EVOLITH_PROPOSAL_JSON. " + cta_map.instrumented_note
    )
    return "\n".join(lines)


__all__ = [
    "CTACriticalPathDiff",
    "CTACriticalPathMap",
    "CTAPhaseKey",
    "CTAPhaseStamp",
    "CriticalPathSegment",
    "CriticalSegmentKind",
    "CrossRankLink",
    "ProposalCriticalPathCheck",
    "compare_cta_critical_paths",
    "fit_rank_clock_offsets_ns",
    "format_cta_critical_path_card",
    "parse_cta_critical_path_payload",
    "validate_proposal_against_critical_path",
    "walk_cta_critical_path",
]

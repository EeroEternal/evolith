"""Rank compact device event samples without inferring wall time or engine coverage."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path


def rank_kernel_events(path: Path, *, steps: int, rank: int, regime: str) -> dict:
    """Use full symbols as identities so kernels sharing a prefix stay separate."""
    if steps <= 0 or rank < 0 or not regime.strip():
        raise ValueError("Specify positive sampled steps, a nonnegative rank and a workload regime")
    raw = path.read_bytes()
    events = json.loads(raw)
    if not isinstance(events, list) or not events:
        raise ValueError("Expected nonempty device event list")
    calls: Counter[str] = Counter()
    durations: Counter[str] = Counter()
    for i, event in enumerate(events):
        if not isinstance(event, list) or len(event) != 2:
            raise ValueError(f"Event {i} must contain a kernel name and duration in microseconds")
        name, us = event
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing kernel name at event {i}")
        if type(us) not in (int, float) or not isfinite(us) or us < 0:
            raise ValueError(f"Invalid duration at event {i}")
        durations[name] += us
        calls[name] += 1
    total = sum(durations.values())
    if not isfinite(total) or total <= 0:
        raise ValueError("Expected positive finite total GPU event time")
    return {
        "schema": "device-event-ranking-v1",
        "scope": "one_rank_summed_device_durations",
        "diagnostic_only": True,
        "regime": regime,
        "rank": rank,
        "steps": steps,
        "source_sha256": sha256(raw).hexdigest(),
        "events": len(events),
        "sum_us": total,
        "kernels": [
            {
                "symbol": name,
                "calls": calls[name],
                "us_per_step": durations[name] / steps,
                "share": durations[name] / total,
            }
            for name in sorted(durations, key=lambda name: (-durations[name], name))
        ],
    }

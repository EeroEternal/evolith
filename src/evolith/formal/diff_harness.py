"""Engine-agnostic differential compiler helpers, counterexample shrinking & BFS state explorer."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable
import shutil
from typing import TypeVar

from pydantic import BaseModel

S = TypeVar("S", bound=Hashable)


def find_cpp_compiler(*, which_fn: Callable[[str], str | None] = shutil.which) -> str | None:
    for name in ("clang++", "g++", "c++"):
        path = which_fn(name)
        if path is not None:
            return path
    return None


def shrink_failing_input(
    sample: tuple[int, ...],
    is_bad: Callable[[tuple[int, ...]], bool],
    *,
    min_vals: tuple[int, ...] | None = None,
    max_rounds: int = 8,
) -> tuple[int, ...]:
    """Monotonic coordinate-descent shrink of a failing integer tuple."""
    current = list(sample)
    if not is_bad(tuple(current)):
        return tuple(current)
    floors = list(min_vals) if min_vals is not None else [0] * len(current)

    for _ in range(max_rounds):
        changed = False
        for i in range(len(current)):
            original = current[i]
            floor = floors[i]
            if original <= floor:
                continue
            raw_cands = (
                floor,
                0,
                1,
                2,
                3,
                7,
                8,
                16,
                32,
                original // 2,
                original - 1,
            )
            seen: set[int] = set()
            for cand in raw_cands:
                if cand < floor or cand >= original or cand in seen:
                    continue
                seen.add(cand)
                trial = list(current)
                trial[i] = cand
                if is_bad(tuple(trial)):
                    current = trial
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return tuple(current)


class ExplicitStateBFSResult(BaseModel):
    passed: bool
    explored_states: int
    counterexample_trace: tuple[str, ...] = ()
    violation_detail: str | None = None


def explore_explicit_state_bfs(
    initial_states: Iterable[S],
    step_fn: Callable[[S], Iterable[tuple[str, S]]],
    invariant_fn: Callable[[S], str | None],
    *,
    max_states: int = 50_000,
) -> ExplicitStateBFSResult:
    """Bounded explicit-state BFS invariant model checker returning minimal action witness."""
    visited: set[S] = set()
    queue: deque[tuple[S, tuple[str, ...]]] = deque()
    for s0 in initial_states:
        if s0 not in visited:
            visited.add(s0)
            queue.append((s0, ()))

    while queue:
        state, trace = queue.popleft()
        err = invariant_fn(state)
        if err is not None:
            return ExplicitStateBFSResult(
                passed=False,
                explored_states=len(visited),
                counterexample_trace=trace,
                violation_detail=err,
            )
        if len(visited) >= max_states:
            break
        for action_label, nxt in step_fn(state):
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, (*trace, action_label)))
                if len(visited) >= max_states:
                    break
    return ExplicitStateBFSResult(
        passed=True,
        explored_states=len(visited),
    )

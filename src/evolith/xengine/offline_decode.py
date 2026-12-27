"""CUDA graph boundaries for isolated, single-device XEngine experiments."""

from collections.abc import Callable, Mapping
from typing import Protocol
from weakref import ref


class DecodeRunner(Protocol):
    @property
    def decode_graphs(self) -> Mapping[int, object]: ...

    def _run_decode_bucket_forward(self, bucket: int) -> None: ...

    def recapture_graphs(self) -> list[str]: ...


def observe_decode_prefix(
    runner: DecodeRunner, bucket: int, length: int, step: Callable[[int, int], None]
) -> None:
    """Use eager forwards even when a previous trial has captured temporary graphs."""
    for pos in range(length):
        step(bucket, pos)
        runner._run_decode_bucket_forward(bucket)


def run_decode_trials(
    runner: DecodeRunner,
    *,
    trials: Callable[[], None],
    synchronize: Callable[[], None],
    hooks_restored: Callable[[], bool],
    reset_inputs: Callable[[], None],
) -> None:
    """Return only after replacing every stock graph. Discard the runner on error."""
    # Strong references would keep the old CUDA graph pool alive during recapture.
    previous = {bucket: ref(graph) for bucket, graph in runner.decode_graphs.items()}
    if not previous:
        raise RuntimeError("No stock decode graphs")
    trials()
    synchronize()
    if not hooks_restored():
        raise RuntimeError("Trial hooks still active")
    reset_inputs()
    prior = [*previous.values(), *(ref(graph) for graph in runner.decode_graphs.values())]
    stages = runner.recapture_graphs()
    synchronize()
    current = runner.decode_graphs
    if "decode" not in stages or current.keys() != previous.keys():
        raise RuntimeError("Incomplete stock graph recapture")
    if len({id(graph) for graph in current.values()}) != len(current):
        raise RuntimeError("Shared decode graph across buckets")
    if any(
        not callable(getattr(graph, "replay", None)) or any(graph is old() for old in prior)
        for graph in current.values()
    ):
        raise RuntimeError("Invalid or stale decode graph after recapture")

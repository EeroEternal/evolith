from weakref import ref

import pytest

from evolith.xengine import observe_decode_prefix, run_decode_trials


class Graph:
    def replay(self):
        pytest.fail("Observation must not replay a stock graph")


class Runner:
    def __init__(self, fault=None):
        self.fault = fault
        self.events = []
        self.decode_graphs = {1: Graph(), 2: Graph()}

    def _run_decode_bucket_forward(self, bucket):
        self.events.append(("forward", bucket))

    def trials(self):
        self.events.append("trials")
        if self.fault == "temporary":
            self.decode_graphs = {1: Graph(), 2: Graph()}

    def recapture_graphs(self):
        self.events.append("recapture")
        if self.fault == "exception":
            raise RuntimeError("capture failed")
        if self.fault in ("stale", "temporary"):
            self.decode_graphs[1] = Graph()
        else:
            old = ref(self.decode_graphs[1])
            self.decode_graphs.clear()
            assert old() is None
            self.decode_graphs.update({1: Graph(), 2: Graph()})
        if self.fault == "alias":
            self.decode_graphs[2] = self.decode_graphs[1]
        if self.fault == "invalid":
            self.decode_graphs[2] = object()
        if self.fault == "partial":
            del self.decode_graphs[2]
        if self.fault == "wrong bucket":
            self.decode_graphs[4] = self.decode_graphs.pop(2)
        return [] if self.fault == "inactive" else ["decode"]

    def run(self):
        run_decode_trials(
            self,
            trials=self.trials,
            synchronize=lambda: self.events.append("sync"),
            hooks_restored=lambda: self.fault != "hooks",
            reset_inputs=lambda: self.events.append("reset"),
        )
        self.events.append("resume")


def test_observe_decode_prefix_uses_eager_forward_for_each_position():
    runner = Runner()
    observe_decode_prefix(runner, 2, 2, lambda m, pos: runner.events.append(("input", m, pos)))
    assert runner.events == [("input", 2, 0), ("forward", 2), ("input", 2, 1), ("forward", 2)]


def test_each_trial_group_finishes_recapture_before_resume():
    runner = Runner()
    runner.run()
    runner.run()
    assert runner.events == ["trials", "sync", "reset", "recapture", "sync", "resume"] * 2


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("hooks", "hooks still active"),
        ("exception", "capture failed"),
        ("partial", "Incomplete"),
        ("wrong bucket", "Incomplete"),
        ("inactive", "Incomplete"),
        ("stale", "stale"),
        ("temporary", "stale"),
        ("alias", "Shared"),
        ("invalid", "Invalid"),
    ],
)
def test_failed_recapture_never_resumes(fault, message):
    runner = Runner(fault)
    with pytest.raises(RuntimeError, match=message):
        runner.run()
    assert "resume" not in runner.events
    if fault == "hooks":
        assert runner.events == ["trials", "sync"]

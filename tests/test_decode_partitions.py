import json

import pytest

from evolith.xengine.decode_partitions import propose_partitions


def sample(rows, us, ref=0, repeat=0):
    return dict(
        rows=rows,
        durations_us=[us, us * 20, us],
        reference_mismatches=ref,
        repeat_mismatches=repeat,
    )


def test_exact_cover_excludes_failed_widths_and_beats_greedy(tmp_path):
    p = tmp_path / "samples.json"
    samples = [
        sample(2, 4),
        sample(4, 5),
        sample(6, 8),
        sample(8, 1, ref=1),
        sample(1, 1, repeat=1),
    ]
    data = dict(experiment_sha256="f" * 64, observed_rows=[8, 3, 10], samples=samples)
    p.write_text(json.dumps(data))
    report = propose_partitions(p)
    assert report["diagnostic_only"] and report["excluded_widths"] == [1, 8]
    assert report["plans"][0] == {"rows": 3, "status": "no_exact_cover"}
    assert report["plans"][1]["chunks"] == [4, 4]
    assert report["plans"][1]["estimated_us"] == 10
    assert report["plans"][2]["chunks"] == [6, 4]
    samples.reverse()
    p.write_text(json.dumps(data))
    assert propose_partitions(p)["plans"] == report["plans"]


def test_minimize_launches_and_reject_bad_evidence(tmp_path):
    p = tmp_path / "samples.json"
    data = dict(experiment_sha256="a" * 64, observed_rows=[4], samples=[sample(2, 1), sample(4, 2)])
    p.write_text(json.dumps(data))
    assert propose_partitions(p)["plans"][0]["chunks"] == [4]
    for bad in [
        sample(2, 1),
        sample(True, 1),
        sample(0, 1),
        sample(1, float("nan")),
        sample(1, 0),
        sample(1, 1, ref=-1),
    ]:
        p.write_text(json.dumps(dict(data, samples=data["samples"] + [bad])))
        with pytest.raises(ValueError):
            propose_partitions(p)


def test_exact_cost_against_exhaustive_partitions(tmp_path):
    from itertools import combinations_with_replacement

    p = tmp_path / "observations.json"
    for costs in ({1: 3, 3: 5, 4: 7}, {2: 2, 5: 4}, {4: 3, 6: 3, 7: 4}):
        data = {
            "experiment_sha256": "4" * 64,
            "observed_rows": list(range(1, 15)),
            "samples": [sample(w, us) for w, us in costs.items()],
        }
        p.write_text(json.dumps(data))
        for plan in propose_partitions(p)["plans"]:
            n = plan["rows"]
            oracle = [
                (sum(costs[w] for w in parts), len(parts))
                for k in range(1, n // min(costs) + 1)
                for parts in combinations_with_replacement(costs, k)
                if sum(parts) == n
            ]
            if oracle:
                assert sum(plan["chunks"]) == n
                assert (plan["estimated_us"], len(plan["chunks"])) == min(oracle)
            else:
                assert plan["status"] == "no_exact_cover"

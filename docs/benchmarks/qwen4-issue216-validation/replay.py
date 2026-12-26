"""Recompute diagnostic results from the archived measurements, without GPU access."""

import json
from pathlib import Path
from statistics import median

from evolith.lab.measurement import decide


def summarize(folder: Path) -> dict:
    def read(name):
        return json.loads((folder / name).read_text())

    obs = read("observe.json")
    result = {"device": obs["gpu"], "gdn_shape": obs["gdn"], "component": {}, "decode": {}}
    for row in obs["rows"]:
        assert row["calls"] == 40 and row["weight"] == [2048, 4096]
        timing = decide(row["baseline_us"], row["candidate_us"])
        result["component"][str(row["m"])] = dict(
            paired_speedup=timing.speedup,
            lower99=timing.lower_bound,
            equal_bf16=row["exact"],
            timing_reasons=timing.reasons,
        )
    if obs["graphs"]:
        for m in (2, 8, 12):
            pairs = read(f"pairs{m}.json")
            assert len(pairs) == 5
            metrics = {}
            for arm in ("baseline", "candidate"):
                samples = [p[arm] for p in pairs]
                for s in samples:
                    assert s["tokens"] == samples[0]["tokens"]
                    assert len(s["tokens"]) == 64 and all(len(t) == m for t in s["tokens"])
                    assert s["dispatches"] == 40 * (63 + obs["prompt_tokens"])
                    assert abs(s["output_tps"] * s["elapsed_us"] / 1e6 - 64 * m) < 1e-6
                metrics[arm] = {
                    k: median(s[k] for s in samples) for k in ("output_tps", "ttft_ms", "tpot_ms")
                }
            mismatches = []
            for p in pairs:
                a, b = p["baseline"]["tokens"], p["candidate"]["tokens"]
                diff = [
                    i + 1
                    for i, (x, y) in enumerate(zip(a, b, strict=True))
                    if any(u[0] != v[0] for u, v in zip(x, y, strict=True))
                ]
                assert (not diff) == p["greedy_equal"] and (a == b) == p["top2_equal"]
                mismatches.append(min(diff) if diff else None)
            timing = decide(
                [p["baseline"]["elapsed_us"] for p in pairs],
                [p["candidate"]["elapsed_us"] for p in pairs],
            )
            result["decode"][str(m)] = dict(
                **metrics,
                first_token_mismatch=mismatches,
                paired_speedup=timing.speedup,
                lower99=timing.lower_bound,
                timing_reasons=timing.reasons,
                top2_parity=all(p["top2_equal"] for p in pairs),
            )
        check = read("control.json")
        assert check["top2_equal"] and check["m"] == 10 and check["dispatches"] == [2680, 2680]
        assert {(v["m"], tuple(v["weight"]), v["count"]) for v in check["prefill"]} == {
            (m, (n, 2048), calls) for m in (95, 96, 97) for n, calls in ((12352, 30), (9856, 10))
        }
    else:
        for m in (8, 2, 12, 10):
            row = read(f"eager{m}.json")
            assert row["m"] == m and row["candidate_calls"] == 40 * (obs["prompt_tokens"] + 3)
            a, b = [s["tokens"] for s in row["arms"]]
            assert len(a) == len(b) == 4 and all(len(x) == m for x in a + b)
            result["decode"][str(m)] = dict(
                top2_parity=a == b,
                greedy_equal=all(
                    u[0] == v[0]
                    for x, y in zip(a, b, strict=True)
                    for u, v in zip(x, y, strict=True)
                ),
            )
        assert result["decode"]["10"]["top2_parity"]
    return result


if __name__ == "__main__":
    for sku in ("rtx6000d", "rtx5090"):
        print(json.dumps(summarize(Path(__file__).parent / sku), indent=2))

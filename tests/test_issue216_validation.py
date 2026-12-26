"""Replay the two independent TP1 diagnostic archives and their negative controls."""
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/benchmarks/qwen4-issue216-validation"


def test_issue216_full_runner_rejection() -> None:
    summarize = runpy.run_path(str(ARCHIVE / "replay.py"))["summarize"]
    results = summarize(ARCHIVE / "rtx6000d")
    assert results["device"] == "NVIDIA RTX 6000D"
    assert results["gdn_shape"] == [12352, 2048]
    for m, first in (("2", 17), ("8", 2), ("12", 2)):
        measured = results["decode"][m]
        assert measured["first_token_mismatch"] == [first] * 5
        assert not measured["top2_parity"]
        assert measured["lower99"] < 1.03
        assert measured["timing_reasons"]
    eager = summarize(ARCHIVE / "rtx5090")
    assert eager["device"] == "NVIDIA GeForce RTX 5090"
    assert eager["decode"]["10"]["top2_parity"]
    assert all("lower99" not in arm for arm in eager["decode"].values())


def test_issue216_dispositions_preserve_hardware_boundaries() -> None:
    entry = ROOT / "knowledge_packs/upstream/vllm/0.36.0/skinny_gemm.json"
    outcomes = {o["experiment_id"]: o for o in json.loads(entry.read_text())["project_outcomes"]}
    for sku, status in (("rtx6000d", "rejected_safety"), ("rtx5090", "capability_gap")):
        outcome = outcomes[f"issue216-{sku}-xengine-tp1"]
        obs = json.loads((ARCHIVE / sku / "observe.json").read_text())
        assert outcome["status"] == status
        assert outcome["hardware_name"] == obs["gpu"]
        assert (ROOT / outcome["evidence_relpath"]).is_file()
        assert obs["prompt_tokens"] == 4
        assert obs["offload"] == (32 if sku == "rtx5090" else 0)
        assert {row["m"] for row in obs["rows"]} == {1, 2, 4, 8, 12}
        for row in obs["rows"]:
            assert len(row["baseline_us"]) == len(row["candidate_us"]) == 15

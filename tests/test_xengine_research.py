import json
import sqlite3

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.proposer import parse_proposal_metadata
from evolith.xengine.research import (
    ResearchContext,
    failure_lesson,
    forecast,
    public_diagnostics,
    scope_key,
    screen_result,
)
from evolith.xengine.research_catalog import CARDS, recommend, search, sync
from evolith.xengine.research_diagnostics import Diagnostics
from evolith.xengine.task import CandidateStatus, ProposalMetadata, ScreenDecision, XEngineRSITask


def tree(revision="a", blob="b"):
    return {
        "sha": revision * 40,
        "truncated": False,
        "tree": [{"type": "blob", "sha": blob * 40, "path": "techniques/example/warp-study.md"}],
    }


def test_sync_idempotent_and_review_boundary(tmp_path):
    db = tmp_path / "db"
    data = tree()
    path = data["tree"][0]["path"]
    assert sync(db, data)["added"] == [path]
    assert sync(db, data)["added"] == []
    assert sync(db, tree("c", "d"))["changed"] == [path]
    assert sync(db, tree("c", "d"))["changed"] == []
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM snapshots").fetchone()[0] == 2
    for invalid in [
        tree("c", "f"),
        dict(data, truncated=True),
        dict(data, tree=[]),
        dict(data, tree=data["tree"] * 2),
        dict(data, tree=[dict(data["tree"][0], path="techniques/a/../x.md")]),
    ]:
        with pytest.raises(ValueError):
            sync(db, invalid)
    found = search(db, "warp study", 10)
    assert len(found) == 1 and found[0]["blob"] == "d" * 40 and not found[0]["reviewed"]
    assert all(card.path != path for card in CARDS)
    assert search(db, "straggler", 1)[0]["reviewed"]
    data["tree"][0]["path"] = "techniques/example/new.md"
    diff = sync(db, dict(data, sha="e" * 40))
    assert diff["removed"] == [path] and len(diff["added"]) == 1


def test_recommend_uses_observed_cost_and_hardware():
    assert not recommend({}, True)
    assert not recommend({"launch_gap": 5}, False)
    phases = {"collectives": 40, "launch_gap": 20}
    assert "straggler" in recommend(phases, True)[0].key
    phases["launch_gap"] = 80
    assert recommend(phases, True)[0].cuda_only


def test_cli_import_and_search(tmp_path):
    path = tmp_path / "tree.json"
    path.write_text(json.dumps(tree()))
    db = str(tmp_path / "index")
    cli = CliRunner()
    result = cli.invoke(app, ["research", "sync", "--tree", str(path), "--index", db])
    assert result.exit_code == 0 and json.loads(result.stdout)["total"] == 1
    result = cli.invoke(app, ["research", "search", "warp study", "--index", db])
    assert json.loads(result.stdout)[0]["reviewed"] is False


def observations():
    def sample(i, tps):
        return dict(scope="a" * 64, run_id=f"{i:064x}", output_tps=tps)

    return dict(
        scope="a" * 64,
        origin="public_screen",
        evidence_sha256="b" * 64,
        aa=[dict(first=sample(i, 100), second=sample(i + 3, 101)) for i in range(3)],
        sequential_speculation=dict(
            draft_us=8, verify_us=15, ordinary_us_per_token=10, max_emitted_tokens=2
        ),
        collective=dict(
            world_size=2,
            clock_error_ns=1,
            payload_bytes=256,
            alignment_sha256="b" * 64,
            reference_sha256="c" * 64,
            matched_reference_ns=20,
            ranks=[
                dict(rank=0, aligned_enter_ns=1, aligned_exit_ns=130),
                dict(rank=1, aligned_enter_ns=110, aligned_exit_ns=130),
            ],
        ),
    )


def diagnose(payload):
    return Diagnostics.model_validate_json(json.dumps(payload)).analyze()


def test_cheap_counter_experiments(tmp_path):
    data = observations()
    result = diagnose(data)
    assert not result["admission_authority"]
    assert result["aa"]["max_abs_gain"] == pytest.approx(0.01)
    assert result["collective"]["next_probe"] == "compare_pre_collective_rank_work"
    assert result["sequential_speculation"]["next_probe"] == "defer"
    data["collective"]["ranks"][1]["aligned_enter_ns"] = 2
    assert diagnose(data)["collective"]["next_probe"] == "replay_matched_collective"
    data["collective"]["clock_error_ns"] = 30
    assert diagnose(data)["collective"]["next_probe"] == "unresolved"
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps(data))
    out = CliRunner().invoke(app, ["research", "diagnose", str(obs)])
    assert json.loads(out.stdout) == diagnose(data)


@pytest.mark.parametrize(
    "bad", ["missing", "duplicate", "clock", "scope", "run", "few", "nan", "bool"]
)
def test_reject_incomplete_diagnostics(bad):
    data = observations()
    rank = data["collective"]["ranks"][1]
    first = data["aa"][0]["first"]
    if bad == "missing":
        data["collective"]["ranks"].pop()
    if bad == "duplicate":
        rank["rank"] = 0
    if bad == "clock":
        rank["aligned_enter_ns"] = 190
    if bad == "scope":
        first["scope"] = "b" * 64
    if bad == "run":
        first["run_id"] = data["aa"][1]["second"]["run_id"]
    if bad == "few":
        data["aa"].pop()
    if bad == "nan":
        first["output_tps"] = float("nan")
    if bad == "bool":
        first["output_tps"] = True
    with pytest.raises(ValueError):
        diagnose(data)


def test_scoped_cta_forecast_and_synthetic_isolation(tmp_path):
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path)
    scope = scope_key(task, "a" * 64)
    assert scope != scope_key(task, "b" * 64)
    assert scope != scope_key(task.model_copy(update={"screen_repeats": 3}), "a" * 64)
    task.baseline_cache_dir.mkdir(parents=True)
    diagnostics = task.baseline_cache_dir / f"{scope}-diagnostics.json"
    diagnostics.write_text(
        json.dumps(dict(observations(), scope=scope, origin="synthetic", aa=[], collective=None))
    )
    assert public_diagnostics(task, scope) == {"gap": "unmatched_observations"}
    trace = task.baseline_cache_dir / f"{scope}-cta.json"
    meta = ProposalMetadata(target_segment="k", expected_cut_us=7, theoretical_floor_us=5)
    assert (
        forecast(meta, ResearchContext.capture(task, scope), None, task)["critical_path"]
        == "unmeasured"
    )
    payload = dict(
        scope=scope,
        origin="public_screen",
        stamps=[dict(rank=0, kernel_id="k", phase="math", cta_id=0, start_ns=0, end_ns=10000)],
    )
    trace.write_text(json.dumps(payload))
    plan = forecast(meta, ResearchContext.capture(task, scope), None, task)
    assert plan["critical_path"] == "revise" and plan["check"]["matched_segment_us"] == 10
    assert (
        forecast(
            meta.model_copy(update={"expected_cut_us": 4}),
            ResearchContext.capture(task, scope),
            None,
            task,
        )["critical_path"]
        == "consistent"
    )
    trace.write_text(json.dumps(dict(payload, scope="b" * 64)))
    assert (
        forecast(meta, ResearchContext.capture(task, scope), None, task)["critical_path"]
        == "unusable_trace"
    )


def test_forecast_is_immutable_and_null_is_not_zero(tmp_path):
    with XEngineArchive(tmp_path / "archive") as archive:
        archive.start_candidate("one", 1, None, b"diff", "s")
        archive.record_forecast("one", "a", {"expected_screen_gain": 0.04})
        with pytest.raises(sqlite3.IntegrityError):
            archive.record_forecast("one", "a", {"expected_screen_gain": 0})
        assert not archive.research_history("b")
        assert "error" not in archive.research_history("a")[0]
    bad = ScreenDecision(passed=False, gain=0.5, reasons=["parity mismatch"])
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path)
    assert screen_result(bad, tmp_path / "archive", tmp_path, task)["screen_gain"] is None
    assert screen_result(ScreenDecision(passed=True), None, tmp_path, task)["screen_gain"] is None
    assert failure_lesson(CandidateStatus.FAILED, "throughput")["mechanism"] == "execution_failure"
    for bad_value in ["true", "NaN", "Infinity", '"0.4"']:
        m = parse_proposal_metadata(
            'EVOLITH_PROPOSAL_JSON: {"niche_key":"good","expected_screen_gain":' + bad_value + "}"
        )
        assert m.niche_key == "good" and m.expected_screen_gain is None


def test_bundle_is_pinned_and_searchable_without_injecting_raw_text(tmp_path):
    import hashlib
    from zipfile import ZipFile

    data = tree()
    body = b"Unreviewed prose mentioning Hopper"
    data["tree"][0]["sha"] = hashlib.sha1(
        b"blob %d\0" % len(body) + body, usedforsecurity=False
    ).hexdigest()
    member = "inference-optimization-" + data["sha"] + "/" + data["tree"][0]["path"]
    db = tmp_path / "db"
    bundle = tmp_path / "source.zip"
    with ZipFile(bundle, "w") as archive:
        archive.writestr(member, body + b" changed")
    with pytest.raises(ValueError, match="differs"):
        sync(db, data, bundle=bundle)
    assert not search(db, "hopper", 1)
    with ZipFile(bundle, "w") as archive:
        archive.writestr(member, body)
    assert sync(db, data, bundle=bundle)["indexed"] == 1
    result = search(db, "hopper", 1)
    assert result[0]["reviewed"] is False and "Unreviewed prose" not in str(result)


def test_history_is_read_only_and_filters_scope(tmp_path):
    db = tmp_path / "history.sqlite3"
    with XEngineArchive(db) as archive:
        archive.start_candidate("one", 1, None, b"diff", "s")
        archive.record_forecast(
            "one",
            "a",
            {"expected_screen_gain": 0.01, "diagnostics": {"aa": {"max_abs_gain": 0.02}}},
        )
        archive.record_event("one", "public_screen", detail=json.dumps(dict(screen_gain=0.0)))
        archive.finish_candidate(
            "one", CandidateStatus.VERIFY_REJECTED, "dir", "hidden tpot regressed"
        )
    raw = db.read_bytes()
    cli = CliRunner()
    output = cli.invoke(app, ["research", "history", "a", "--archive", str(db)])
    item = json.loads(output.stdout)[0]
    assert item["error"] == -0.01 and item["inside_aa_range"]
    assert item["mechanism"] == "latency" and "hidden" not in output.stdout
    assert raw == db.read_bytes()


def test_unmatched_public_tier_never_calibrates(tmp_path):
    from evolith.xengine.task import TierMetric

    path = tmp_path / "metrics"
    row = TierMetric(
        label="other",
        repeat=1,
        output_throughput_tok_s=100,
        median_ttft_ms=10,
        mean_tpot_ms=10,
        p99_itl_ms=10,
    )
    path.write_text(json.dumps({"tiers": [row.model_dump()]}))
    task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path)
    assert (
        screen_result(ScreenDecision(passed=True, gain=0.3), path, path, task)["screen_gain"]
        is None
    )


def test_fixed_work_probe_uses_observations_and_flags_impossible_target():
    from evolith.xengine.profiling import PhaseSlice, StepPhaseMap
    from evolith.xengine.research import phase_probe

    def phase(name, ms):
        return PhaseSlice(phase_id=name, duration_ms=ms, cost_share=ms / 10, niche_key="example")

    phases = StepPhaseMap(source="fixture", total_step_ms=10, phases=(phase("a", 1), phase("b", 2)))
    assert phase_probe(None, 0.2)["next_probe"] == "collect_public_step_trace"
    probe = phase_probe(phases, 0.5)
    assert probe["phase"] == "b" and probe["next_probe"] == "defer_single_phase"
    assert probe["required_cut_ms"] == pytest.approx(10 / 3)
    assert phase_probe(phases, 0.1)["next_probe"] == "measure_phase_floor"


def test_watch_recovers_after_incomplete_tree(monkeypatch, tmp_path):
    from evolith import cli_research

    updates = iter([dict(tree(), truncated=True), tree()])
    monkeypatch.setattr(cli_research, "read_tree", lambda _: next(updates))
    monkeypatch.setattr("evolith.xengine.research_catalog.read_documents", lambda *_: {})
    sleeps = []

    def sleep(interval):
        sleeps.append(interval)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli_research.time, "sleep", sleep)
    db = tmp_path / "watch"
    CliRunner().invoke(app, ["research", "sync", "--interval-seconds", "300", "--index", str(db)])
    assert sleeps == [300, 300]
    assert search(db, "warp study", 1)


def test_rank_counterfactuals_are_order_invariant_and_account_for_error(tmp_path):
    from evolith.xengine.research_diagnostics import counter_experiments

    data = observations()
    collective = data["collective"]
    result = diagnose(data)
    assert result["collective"]["attribution"] == "arrival_skew"
    assert result["collective"]["single_rank_entry_cut_ns"] == [107, 111]
    assert result["collective"]["last_exit_ranks"] == [0, 1]
    assert result["collective"]["rank_offsets"][0]["until_last_arrival_ns"] == 109
    collective["ranks"].reverse()
    assert diagnose(data) == result
    experiments = counter_experiments(result, 0.03, expected_gain=0.005)
    by_test = {e["test"]: e for e in experiments}
    assert by_test["aa_resolution"]["outcome"] == "unresolved"
    assert by_test["accept_all_drafts"]["outcome"] == "below_target"
    assert by_test["advance_last_rank"]["ranks"] == [1]
    assert by_test["replace_collective_tail"]["excess_ns"] == [0, 2]
    collective["world_size"] = 3
    collective["ranks"].append(dict(rank=2, aligned_enter_ns=109, aligned_exit_ns=127))
    tied = diagnose(data)["collective"]
    assert tied["last_ranks"] == [1, 2]
    assert tied["single_rank_entry_cut_ns"] == [0, 3]
    assert tied["last_exit_ranks"] == [0, 1]
    obs = tmp_path / "obs.json"
    obs.write_text(json.dumps(data))
    out = CliRunner().invoke(app, ["research", "diagnose", str(obs), "--target-gain", "0.03"])
    assert json.loads(out.stdout)["counter_experiments"] == counter_experiments(diagnose(data), 0.03)


def test_automatic_counter_experiments_follow_public_scope(tmp_path):
    from evolith.xengine.research import feedback_card
    from evolith.xengine.profiling import PhaseSlice, StepPhaseMap

    task = XEngineRSITask(
        project_root=tmp_path, source_repo=tmp_path, hardware_profile="sm120-8x6000d-tp8",
        model_id="DeepSeek-V4.1-Flash", image="vllm/vllm-openai:v0.35.0",
    )
    scope = scope_key(task, "b" * 64)
    task.baseline_cache_dir.mkdir(parents=True)
    path = task.baseline_cache_dir / f"{scope}-diagnostics.json"
    data = dict(observations(), scope=scope, aa=[])
    collective = data["collective"]
    collective["world_size"] = task.resolved_hardware_profile().world_size
    for i in range(2, collective["world_size"]):
        collective["ranks"].append(dict(rank=i, aligned_enter_ns=10, aligned_exit_ns=130))
    path.write_text(json.dumps(data))
    ctx = ResearchContext.capture(task, scope)
    phases = StepPhaseMap(source="test", total_step_ms=10, phases=(
        PhaseSlice(phase_id="launch_gap", duration_ms=0.01, cost_share=0.001, niche_key="launch"),
    ))
    plan = forecast(ProposalMetadata(), ctx, phases, task)
    assert not plan["admission_authority"]
    checks = {e["test"]: e for e in plan["counter_experiments"]}
    assert checks["advance_last_rank"]["entry_cut_ns"] == [98, 102]
    assert checks["remove_largest_serial_phase"]["outcome"] == "below_target"
    assert "last arrivals [1]" in feedback_card([], task, phases, ctx.diagnostics)
    assert scope_key(task.model_copy(update={"image": "vllm/vllm-openai:v0.31.0"}), "b" * 64) != scope
    path.write_text(json.dumps(dict(data, origin="synthetic")))
    untrusted = ResearchContext.capture(task, scope)
    assert forecast(ProposalMetadata(), untrusted, None, task)["counter_experiments"] == []

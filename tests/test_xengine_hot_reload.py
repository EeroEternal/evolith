"""Unit & integration tests for Evolith's weight-resident `xengine` hot-reload client & guard."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tarfile
import threading
from typing import Any

import pytest

from evolith.core.xengine_hot_reload import (
    DeadSymbolBlacklist,
    HotReloadResponse,
    HotReloadTier,
    PatchHotReloadPlan,
    XEngineHotReloadClient,
    classify_xengine_patch_for_hot_reload,
    classify_xengine_patch_from_archive,
    normalize_http_base_url,
    run_resident_hot_reload_screen,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.task import CandidateStatus, XEngineRSITask
from evolith.xengine.workspace import PatchStats


def _write_file(root: Path, rel: str, content: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _make_tar_gz(src_dir: Path, archive_path: Path) -> Path:
    with tarfile.open(archive_path, "w:gz") as tf:
        for file_path in sorted(src_dir.rglob("*")):
            if file_path.is_file():
                tf.add(file_path, arcname=file_path.relative_to(src_dir).as_posix())
    return archive_path


def test_classify_hot_fast_hot_graph_and_cold_restart(tmp_path: Path) -> None:
    base = tmp_path / "base"
    cand = tmp_path / "cand"

    orig_sampler = "def pick(x):\n    return x + 1\n"
    edit_sampler = "def pick(x):\n    return x + 2\n"
    _write_file(base, "worker/xengine_worker/sampler.py", orig_sampler)
    _write_file(cand, "worker/xengine_worker/sampler.py", edit_sampler)

    fast = classify_xengine_patch_for_hot_reload(["worker/xengine_worker/sampler.py"], base, cand)
    assert fast.tier == HotReloadTier.HOT_FAST
    assert not fast.recapture_graphs
    assert fast.is_hot_eligible
    assert fast.changed_symbol_tags == ("sampler:pick",)

    orig_model = (
        "class Qwen4StepRunner:\n"
        "    def __init__(self):\n"
        "        self.x = 1\n"
        "    def _run_decode_bucket_forward(self, b):\n"
        "        return b\n"
    )
    edit_model = (
        "class Qwen4StepRunner:\n"
        "    def __init__(self):\n"
        "        self.x = 1\n"
        "    def _run_decode_bucket_forward(self, b):\n"
        "        return b + 1\n"
    )
    _write_file(base, "worker/xengine_worker/models/qwen4_sm120.py", orig_model)
    _write_file(cand, "worker/xengine_worker/models/qwen4_sm120.py", edit_model)

    graph = classify_xengine_patch_for_hot_reload(
        ["worker/xengine_worker/models/qwen4_sm120.py"], base, cand
    )
    assert graph.tier == HotReloadTier.HOT_GRAPH
    assert graph.recapture_graphs
    assert graph.changed_symbol_tags == ("qwen4_sm120:Qwen4StepRunner._run_decode_bucket_forward",)

    # Archive-based classifier matches directory-based classifier.
    archive = _make_tar_gz(base, tmp_path / "baseline.tar.gz")
    from_arc = classify_xengine_patch_from_archive(
        ["worker/xengine_worker/models/qwen4_sm120.py"], archive, cand
    )
    assert from_arc.tier == HotReloadTier.HOT_GRAPH
    assert from_arc.changed_symbol_tags == graph.changed_symbol_tags

    # Rust change forces cold restart.
    _write_file(base, "crates/xe-scheduler/src/serve_loop.rs", "fn a() {}\n")
    _write_file(cand, "crates/xe-scheduler/src/serve_loop.rs", "fn a() { let _ = 1; }\n")
    rust_plan = classify_xengine_patch_for_hot_reload(
        ["crates/xe-scheduler/src/serve_loop.rs"], base, cand
    )
    assert rust_plan.tier == HotReloadTier.COLD_RESTART
    assert not rust_plan.is_hot_eligible

    # __init__ edit forces cold restart.
    init_edit = orig_model.replace("self.x = 1", "self.x = 2")
    _write_file(cand, "worker/xengine_worker/models/qwen4_sm120.py", init_edit)
    init_plan = classify_xengine_patch_for_hot_reload(
        ["worker/xengine_worker/models/qwen4_sm120.py"], base, cand
    )
    assert init_plan.tier == HotReloadTier.COLD_RESTART
    assert any("__init__" in r for r in init_plan.cold_reasons)

    # Forbidden control-plane module forces cold restart.
    _write_file(base, "worker/xengine_worker/runtime_loop.py", "def f():\n    return 1\n")
    _write_file(cand, "worker/xengine_worker/runtime_loop.py", "def f():\n    return 2\n")
    forb = classify_xengine_patch_for_hot_reload(
        ["worker/xengine_worker/runtime_loop.py"], base, cand
    )
    assert forb.tier == HotReloadTier.COLD_RESTART


def test_dead_symbol_blacklist_scenario_isolation_and_incumbent_clear(tmp_path: Path) -> None:
    bl_path = tmp_path / "dead_symbols.json"
    bl_a = DeadSymbolBlacklist(bl_path, scenario_key="sm120-6000d|short")
    bl_b = DeadSymbolBlacklist(bl_path, scenario_key="ascend-910c|short")

    bl_a.record_dead_symbols(["qwen4_sm120:dead_fn"], candidate_id="cand-1")

    dead_only = PatchHotReloadPlan(
        tier=HotReloadTier.HOT_GRAPH,
        recapture_graphs=True,
        changed_symbol_tags=("qwen4_sm120:dead_fn",),
    )
    mixed = PatchHotReloadPlan(
        tier=HotReloadTier.HOT_GRAPH,
        recapture_graphs=True,
        changed_symbol_tags=("qwen4_sm120:dead_fn", "qwen4_sm120:live_fn"),
    )

    assert bl_a.check_plan(dead_only) == ("qwen4_sm120:dead_fn",)
    assert bl_a.check_plan(mixed) == ()
    # Hardware/scenario isolation: dead symbols from 6000D must NOT block 910C.
    assert bl_b.check_plan(dead_only) == ()

    # Accepting a new incumbent clears stale dead symbols for that scenario.
    bl_a.clear_on_incumbent_advance("cand-2")
    assert bl_a.check_plan(dead_only) == ()


def test_http_hot_reload_client_roundtrip_and_auth(tmp_path: Path) -> None:
    received: list[tuple[str, dict[str, Any]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((str(self.headers.get("Authorization") or ""), body))
            action = body.get("action")
            if action == "apply" and body.get("modules", [{}])[0].get("module_name") == "xengine_worker.bad":
                resp = {
                    "ok": False,
                    "action": "apply",
                    "cold_reload_required": True,
                    "dirty": False,
                    "error": "init changed",
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(422)
            else:
                resp = {
                    "ok": True,
                    "action": action,
                    "dirty": False,
                    "rebound_symbols": ["sampler:pick"],
                    "call_counts": {"sampler:pick": 7},
                    "dead_symbols": [],
                    "counters_active": action in ("apply", "stats"),
                    "graph_recaptured": False,
                    "rolled_back": action == "rollback",
                    "unwrapped_bindings": 1 if action == "disable_counters" else 0,
                    "elapsed_ms": 12.5,
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = XEngineHotReloadClient(f"http://127.0.0.1:{port}", api_key="secret-tok")
        ping = client.ping()
        assert ping.ok and ping.http_status == 200
        assert received[-1][0] == "Bearer secret-tok"

        base = tmp_path / "b"
        cand = tmp_path / "c"
        _write_file(base, "worker/xengine_worker/sampler.py", "def pick(x):\n    return x\n")
        _write_file(cand, "worker/xengine_worker/sampler.py", "def pick(x):\n    return x + 1\n")
        plan = classify_xengine_patch_for_hot_reload(["worker/xengine_worker/sampler.py"], base, cand)

        res = run_resident_hot_reload_screen(
            "cand-ok",
            plan,
            client=client,
            blacklist=DeadSymbolBlacklist(tmp_path / "bl.json", scenario_key="test"),
            probe_fn=lambda: (True, "exact"),
            bench_fn=lambda: (True, {"tok_s": 512.0}, "gain"),
        )
        assert res.passed
        assert not res.fallback_to_cold
        assert res.bench_metrics == {"tok_s": 512.0}
        assert res.rollback_elapsed_ms == 12.5
        actions = [item[1]["action"] for item in received[1:]]
        assert actions == ["apply", "stats", "disable_counters", "rollback"]

        # Verify HTTP 422 cold_reload_required maps cleanly to fallback_to_cold.
        bad_plan = plan.model_copy(
            update={
                "modules": (
                    plan.modules[0].model_copy(update={"module_name": "xengine_worker.bad"}),
                )
            }
        )
        bad_res = run_resident_hot_reload_screen("cand-bad", bad_plan, client=client)
        assert not bad_res.passed
        assert bad_res.fallback_to_cold
    finally:
        server.shutdown()
        server.server_close()


class _FakeHotReloadClient:
    def __init__(
        self,
        *,
        call_counts: dict[str, int],
        dead_symbols: tuple[str, ...] = (),
        apply_ok: bool = True,
        cold_required: bool = False,
    ) -> None:
        self.call_counts = call_counts
        self.dead_symbols = dead_symbols
        self.apply_ok = apply_ok
        self.cold_required = cold_required
        self.calls: list[str] = []

    def ping(self) -> HotReloadResponse:
        self.calls.append("ping")
        return HotReloadResponse(http_status=200, ok=True, action="ping")

    def apply(
        self,
        plan: PatchHotReloadPlan,
        *,
        flush_prefix_cache: bool = True,
        wrap_counters: bool = True,
    ) -> HotReloadResponse:
        del flush_prefix_cache, wrap_counters
        self.calls.append("apply")
        return HotReloadResponse(
            http_status=200 if self.apply_ok else 422,
            ok=self.apply_ok,
            action="apply",
            cold_reload_required=self.cold_required,
            rebound_symbols=plan.changed_symbol_tags,
            elapsed_ms=250.0,
            graph_recaptured=plan.recapture_graphs,
            graph_recapture_ms=200.0 if plan.recapture_graphs else 0.0,
            error=None if self.apply_ok else "cold restart required",
        )

    def stats(self) -> HotReloadResponse:
        self.calls.append("stats")
        return HotReloadResponse(
            http_status=200,
            ok=True,
            action="stats",
            rebound_symbols=tuple(self.call_counts.keys()),
            call_counts=dict(self.call_counts),
            dead_symbols=self.dead_symbols,
            counters_active=True,
        )

    def disable_counters(self) -> HotReloadResponse:
        self.calls.append("disable_counters")
        return HotReloadResponse(
            http_status=200,
            ok=True,
            action="disable_counters",
            counters_active=False,
            unwrapped_bindings=len(self.call_counts),
        )

    def rollback(
        self,
        *,
        flush_prefix_cache: bool = True,
        recapture_graphs: bool = True,
    ) -> HotReloadResponse:
        del flush_prefix_cache, recapture_graphs
        self.calls.append("rollback")
        return HotReloadResponse(
            http_status=200,
            ok=True,
            action="rollback",
            rolled_back=True,
            elapsed_ms=180.0,
        )


def test_dead_edit_is_detected_rolled_back_and_blocked_in_zero_ms_next_round(
    tmp_path: Path,
) -> None:
    base = tmp_path / "b"
    cand = tmp_path / "c"
    _write_file(base, "worker/xengine_worker/models/qwen4_sm120.py", "def unused(x):\n    return x\n")
    _write_file(cand, "worker/xengine_worker/models/qwen4_sm120.py", "def unused(x):\n    return x + 1\n")
    plan = classify_xengine_patch_for_hot_reload(
        ["worker/xengine_worker/models/qwen4_sm120.py"], base, cand
    )
    bl = DeadSymbolBlacklist(tmp_path / "dead.json", scenario_key="sm120|short")
    bench_called = False

    def _bench() -> tuple[bool, dict[str, Any], str]:
        nonlocal bench_called
        bench_called = True
        return True, {}, "ok"

    client = _FakeHotReloadClient(
        call_counts={"qwen4_sm120:unused": 0},
        dead_symbols=("qwen4_sm120:unused",),
    )
    first = run_resident_hot_reload_screen(
        "cand-dead-1",
        plan,
        client=client,
        blacklist=bl,
        bench_fn=_bench,
    )
    assert not first.passed
    assert first.dead_edit_detected
    assert not first.fallback_to_cold
    assert not bench_called
    assert client.calls == ["apply", "stats", "rollback"]
    assert first.rollback_elapsed_ms == 180.0

    # Round 2 targeting the same symbol is blocked in 0ms without touching the server!
    client.calls.clear()
    second = run_resident_hot_reload_screen(
        "cand-dead-2",
        plan,
        client=client,
        blacklist=bl,
        bench_fn=_bench,
    )
    assert not second.passed
    assert second.dead_symbol_blocked
    assert second.blocked_symbols == ("qwen4_sm120:unused",)
    assert client.calls == []


def test_task_validates_and_auto_enables_hot_reload_url(tmp_path: Path) -> None:
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path,
        propose_only=True,
        xengine_hot_reload_admin_url="http://127.0.0.1:18592/",
    )
    assert task.enable_xengine_hot_reload is True
    assert task.xengine_hot_reload_admin_url == "http://127.0.0.1:18592"
    assert task.dead_symbols_path == task.state_dir / "dead_symbols.json"

    with pytest.raises(ValueError, match="Evolith-HotReload-01"):
        normalize_http_base_url("127.0.0.1:18592")


class _HotReloadLoopWorkspace:
    def __init__(self, task: XEngineRSITask) -> None:
        self.task = task

    def create_candidate(self, candidate_id: str, patches: list[bytes]) -> Path:
        del patches
        path = self.task.candidates_dir / candidate_id
        path.mkdir(parents=True, exist_ok=True)
        _write_file(
            path,
            "worker/xengine_worker/models/qwen4_sm120.py",
            "def unused(x):\n    return x\n",
        )
        return path

    def capture_patch(self, candidate_dir: Path) -> bytes:
        _write_file(
            candidate_dir,
            "worker/xengine_worker/models/qwen4_sm120.py",
            "def unused(x):\n    return x + 1\n",
        )
        return (
            "--- a/worker/xengine_worker/models/qwen4_sm120.py\n"
            "+++ b/worker/xengine_worker/models/qwen4_sm120.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def unused(x):\n"
            "-    return x\n"
            "+    return x + 1\n"
        ).encode("utf-8")

    @contextmanager
    def isolated_proposer_sandbox(
        self, candidate_dir: Path, *, seed_patch: bytes | None = None
    ) -> Iterator[Path]:
        del seed_patch
        yield candidate_dir

    def capture_patch_stats(self, candidate_dir: Path) -> PatchStats:
        patch = self.capture_patch(candidate_dir)
        return PatchStats(
            patch=patch,
            changed_lines=2,
            changed_files=("worker/xengine_worker/models/qwen4_sm120.py",),
        )

    def apply_patch(self, candidate_dir: Path, patch: bytes) -> None:
        del candidate_dir, patch

    def freeze_source(self, source_dir: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        return _make_tar_gz(source_dir, destination)


class _HotReloadLoopProposer:
    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        del candidate_dir, prompt, evidence_dir
        return (
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Edit helper", '
            '"niche_key": "(plane=l1_kernel,focus=helper)", "patch_summary": "Edit helper"}'
        )


class _NeverCalledRemote:
    def __init__(self) -> None:
        self.preflight_calls = 0
        self.screen_calls = 0
        self.verify_calls = 0

    def preflight(self) -> None:
        self.preflight_calls += 1

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        del baseline_hash, baseline_archive
        raise AssertionError("screen_baseline should not run when hot-reload rejects dead edit")

    def screen(self, candidate_id: str, source: Path, evidence: Path) -> Path:
        del candidate_id, source, evidence
        self.screen_calls += 1
        raise AssertionError("remote.screen should not run when hot-reload rejects dead edit")

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence: Path,
    ) -> tuple[Path, Path, Path]:
        del candidate_id, baseline_archive, candidate_archive, evidence
        self.verify_calls += 1
        raise AssertionError("remote.verify should not run when hot-reload rejects dead edit")


def test_xengine_loop_hot_reload_rejects_dead_edit_before_remote_and_blocks_round_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        max_generations=2,
        enable_xengine_hot_reload=True,
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    remote = _NeverCalledRemote()
    client = _FakeHotReloadClient(
        call_counts={"qwen4_sm120:unused": 0},
        dead_symbols=("qwen4_sm120:unused",),
    )
    loop = XEngineRSILoop(
        task,
        workspace=_HotReloadLoopWorkspace(task),
        archive=archive,
        proposer=_HotReloadLoopProposer(),
        remote=remote,
        hot_reload_client=client,
    )

    statuses = loop.run()

    assert statuses == [CandidateStatus.SCREEN_REJECTED, CandidateStatus.SCREEN_REJECTED]
    assert remote.preflight_calls == 0
    assert remote.screen_calls == 0
    assert remote.verify_calls == 0
    # Round 1 executed apply->stats->rollback; Round 2 was blocked in 0ms before apply().
    assert client.calls == ["apply", "stats", "rollback"]
    assert task.dead_symbols_path.exists()
    plan_files = sorted(task.state_dir.rglob("hot-reload-plan.json"))
    screen_files = sorted(task.state_dir.rglob("hot-reload-screen.json"))
    assert len(plan_files) == 2
    assert len(screen_files) == 1
    assert json.loads(screen_files[0].read_text(encoding="utf-8"))["dead_edit_detected"] is True

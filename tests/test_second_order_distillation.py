"""End-to-end and adversarial tests for Controlled Second-Order Knowledge Distillation (Issue #73).

Covers Slice 1 (Ring-1 Zero-Exec Declarative Static Guards & 4-Gate Monotonic Promotion)
and Slice 2 (Ring-2 Evidence-Pinned FactLedger, Causal Attribution Gate `[Evolith-KDG-01]`,
`InvalidationFingerprint` staleness downgrade, APC prefix byte-stability, and `XEngineRSILoop`
/ `xengine-distill` integration).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    evaluate_guard_on_patch,
    verify_guard_self_test,
)
from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    FactFreshness,
    FactKind,
    FactLedger,
    InvalidationFingerprint,
    distill_fact_from_regime_seesaw,
    distill_facts_from_scout_telemetry,
    evaluate_fact_freshness,
)
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.gate_promoter import run_evening_gate_promotion
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.memory_ring import load_memory_ring, load_session_knowledge_delta
from evolith.xengine.redteam import RedTeamRejectedError, run_redteam_gate
from evolith.xengine.task import CandidateStatus, PatchStats, XEngineRSITask


def _make_diff(rel_path: str, added_lines: list[str]) -> bytes:
    body = "\n".join(f"+{line}" for line in added_lines)
    return (
        f"diff --git a/{rel_path} b/{rel_path}\n"
        f"--- a/{rel_path}\n"
        f"+++ b/{rel_path}\n"
        f"@@ -1,2 +1,{len(added_lines) + 2} @@\n"
        f"{body}\n"
    ).encode("utf-8")


def test_guard_dsl_blocks_comment_spoofing_and_unsafe_regex() -> None:
    spec = DeclarativeGuardSpec(
        rule_id="DG-TEST-INT64-01",
        category="indices_offsets",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="stripped_regex",
        forbidden_pattern=r"\.index_copy_\([^#\n]*\bslot_ids_gpu\b",
        unless_accompanied_by=r"\.to\(torch\.int64\)",
        violated_invariant="Uncast int32 `slot_ids_gpu` passed to `index_copy_`",
        why_it_fails="CUDA `index_copy_` requires int64 index tensors",
        canonical_fix="Cast index via `.to(torch.int64)`",
        positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
        positive_bad_snippet="buf.index_copy_(0, self.slot_ids_gpu[:n], src)",
        negative_good_snippet="buf.index_copy_(0, self.slot_ids_gpu[:n].to(torch.int64), src)",
    )
    ok, msg = verify_guard_self_test(spec)
    assert ok is True, msg

    # Negative control 1: Python comment containing `.to(torch.int64)` MUST NOT spoof `unless_accompanied_by`!
    spoof_diff = _make_diff(
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        ["buf.index_copy_(0, self.slot_ids_gpu[:n], src)  # .to(torch.int64)"],
    ).decode("utf-8")
    hits = evaluate_guard_on_patch(spec, spoof_diff)
    assert len(hits) == 1
    assert "[DG-TEST-INT64-01]" in hits[0].message
    assert "| Fix:" in hits[0].message

    # Negative control 2: AST call matcher works without executing code
    ast_spec = DeclarativeGuardSpec(
        rule_id="DG-TEST-AST-CALL-01",
        category="execution_context",
        file_globs=("worker/xengine_worker/**/*.py",),
        scope="added_lines",
        matcher_kind="py_ast_call",
        forbidden_pattern="torch.cuda.empty_cache",
        violated_invariant="`torch.cuda.empty_cache()` called on worker path",
        why_it_fails="Synchronizes all streams and breaks CUDA Graph capture",
        canonical_fix="Reuse pre-allocated StateKeeper buffers",
        positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
        positive_bad_snippet="torch.cuda.empty_cache()",
        negative_good_snippet="buf.zero_()",
    )
    assert verify_guard_self_test(ast_spec)[0] is True

    # Negative control 3: Nested unbounded quantifier rejected at validation time
    with pytest.raises(ValueError, match=r"\[Evolith-GuardDSL-02\]"):
        DeclarativeGuardSpec(
            rule_id="DG-REDOS-01",
            category="anti_cheat",
            file_globs=("**/*.py",),
            forbidden_pattern=r"(a+)+b",
            violated_invariant="x",
            why_it_fails="y",
            canonical_fix="z",
            positive_bad_file="a.py",
            positive_bad_snippet="aaab",
            negative_good_snippet="c",
        )


def test_evening_gate_promoter_protects_accepted_and_near_miss_stones_and_wires_redteam(
    tmp_path: Path,
) -> None:
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
    )
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")

    # 1. Remote crash: uncast int32 index (wasted 2.5 GPU-h)
    bad_patch = _make_diff(
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        ["self.buf.index_copy_(0, self.slot_ids_gpu[:n], src)"],
    )
    archive.start_candidate(
        "g0004-bad",
        1,
        None,
        bad_patch,
        "h1",
        changed_lines=1,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
    )
    archive.finish_candidate(
        "g0004-bad",
        CandidateStatus.SCREEN_REJECTED,
        str(tmp_path / "ev1"),
        "RuntimeError: index_copy_(): Expected a long tensor for index",
        gpu_hours=2.5,
    )

    # 2. Remote Triton recompilation crash: unaligned comp_bt_gpu slice (wasted 1.75 GPU-h)
    bt_patch = _make_diff(
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        ["sub = self.comp_bt_gpu[r_start:r_end]"],
    )
    archive.start_candidate(
        "g0003-recomp",
        2,
        None,
        bt_patch,
        "h2",
        changed_lines=1,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
    )
    archive.finish_candidate(
        "g0003-recomp",
        CandidateStatus.SCREEN_REJECTED,
        str(tmp_path / "ev2"),
        "Screen gate rejected: triton_recompilations=4 > 0",
        gpu_hours=1.75,
    )

    # 3. Positive near-miss stepping stone (+2.88% Verify gain < 3.0% gate) — MUST NOT be blocked!
    stone_patch = _make_diff(
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
        ["use_mla_decode_graph = torch.cuda.is_current_stream_capturing()"],
    )
    archive.start_candidate(
        "g0025-stone",
        3,
        None,
        stone_patch,
        "h3",
        changed_lines=1,
        changed_files=("worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",),
    )
    archive.finish_candidate(
        "g0025-stone",
        CandidateStatus.VERIFY_REJECTED,
        str(tmp_path / "ev3"),
        "geomean gain +2.88% < +3.00%",
        geomean_gain=0.0288,
        gpu_hours=4.0,
    )

    # 4. Accepted incumbent (+5.67% gain) — MUST NOT be blocked!
    acc_patch = _make_diff(
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        ["self.buf.index_copy_(0, self.slot_ids_gpu[:n].to(torch.int64), src)"],
    )
    archive.start_candidate(
        "g0008-acc",
        4,
        None,
        acc_patch,
        "h4",
        changed_lines=1,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
    )
    archive.accept_candidate("g0008-acc", str(tmp_path / "ev4"), 0.0567, gpu_hours=4.1)

    # Negative control: an overly broad candidate rule hitting the +2.88% stepping stone is REJECTED!
    bad_stone_killer = DeclarativeGuardSpec(
        rule_id="DG-BAD-KILL-STONE",
        category="execution_context",
        file_globs=("worker/xengine_worker/**/*.py",),
        forbidden_pattern=r"is_current_stream_capturing|comp_bt_gpu",
        violated_invariant="Overbroad test rule",
        why_it_fails="Hits stepping stone",
        canonical_fix="Narrow pattern",
        positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
        positive_bad_snippet="x = is_current_stream_capturing()",
        negative_good_snippet="x = 1",
    )

    report = run_evening_gate_promotion(
        archive,
        registry_path=task.distilled_guards_path,
        report_path=task.state_dir / "evening-gate-promotion-report.json",
        extra_candidates=(bad_stone_killer,),
    )
    assert "DG-BAD-KILL-STONE" in report.rejected_rule_ids
    assert "DG-PYTORCH-INT64-IDX-01" in report.promoted_rule_ids
    assert "DG-SM120-UNALIGNED-BT-01" in report.promoted_rule_ids
    assert report.total_saved_gpu_hours == pytest.approx(4.25)

    stone_verdict = next(v for v in report.verdicts if v.rule_id == "DG-BAD-KILL-STONE")
    assert stone_verdict.near_miss_false_positives == ("g0025-stone",)

    # Verify live Red-Team enforcement: new candidate repeating unaligned `comp_bt_gpu` slice is blocked locally!
    repeat_bad_stats = PatchStats(
        patch=bt_patch,
        changed_lines=1,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
    )
    with pytest.raises(RedTeamRejectedError, match="DG-SM120-UNALIGNED-BT-01"):
        run_redteam_gate(tmp_path, repeat_bad_stats, task, tmp_path / "ev-rt-block")

    # And the fixed 16B-aligned version passes Red-Team cleanly!
    fixed_bt_patch = _make_diff(
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        ["sub = self._tbo_comp_bt_gpu[u][:u_reqs]"],
    )
    fixed_stats = PatchStats(
        patch=fixed_bt_patch,
        changed_lines=1,
        changed_files=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
    )
    rt_ok = run_redteam_gate(tmp_path, fixed_stats, task, tmp_path / "ev-rt-ok")
    assert rt_ok.passed is True


def test_knowledge_causal_gate_blocks_single_trial_superstition_and_distills_real_round7_scout() -> None:
    fp = InvalidationFingerprint(
        gpu_arch="sm120",
        interconnect="pcie_pxb_dual_numa",
        watched_file_hashes={"scripts/prepare_sm120_overlay.sh": "a" * 64},
        runtime_tags={"flashinfer": "0.7.6"},
    )

    # Negative control 1 (`[Evolith-KDG-01]`): single empirical trial cannot become FALSIFIED_MECHANISM
    with pytest.raises(ValueError, match=r"\[Evolith-KDG-01\]"):
        DistilledFact(
            kind=FactKind.FALSIFIED_MECHANISM,
            evidence_kind=CausalEvidenceKind.TWO_STRIKE_EMPIRICAL,
            subject_key="premature_ban",
            summary="Single failure",
            actionable_rule="Never try again",
            evidence_sha256="b" * 64,
            source_candidate_ids=("g0006",),
            fingerprint=fp,
        )

    # Negative control 2 (`[Evolith-KDG-04]`): unpinned evidence_sha256 rejected
    with pytest.raises(ValueError, match=r"\[Evolith-KDG-04\]"):
        DistilledFact(
            kind=FactKind.RESOURCE_CEILING,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="pxb_ring",
            summary="180 MiB cap",
            actionable_rule="Use 2 slots",
            evidence_sha256="not-a-sha256",
            fingerprint=fp,
        )

    # Replay real empirical SM120 Round-7 scout telemetry JSON from repository!
    repo_root = Path(__file__).resolve().parents[1]
    r7_path = (
        repo_root
        / "docs/benchmarks/sm120_6000d_rsi_20261127/round7_stage1_prefill_green_ctx_scout.json"
    )
    raw_bytes = r7_path.read_bytes()
    payload = json.loads(raw_bytes.decode("utf-8"))
    facts = distill_facts_from_scout_telemetry(
        payload,
        evidence_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        candidate_id="r7-scout",
        fingerprint=fp,
        scope_roots=("worker/xengine_worker/kernels_sm120",),
    )

    by_subj = {f.subject_key: f for f in facts}
    # 1. Exact piecewise crossover extracted on `exp1_mla_prefill.full_cr1`: `T >= 2048`!
    assert "exp1_mla_prefill.full_cr1" in by_subj
    cr1 = by_subj["exp1_mla_prefill.full_cr1"]
    assert cr1.kind == FactKind.CROSSOVER_THRESHOLD
    assert "T >= 2048" in cr1.actionable_rule

    # 2. Sub-families `swa_only` and `compressed_cr64` flagged as falsified across all T
    assert by_subj["exp1_mla_prefill.swa_only"].kind == FactKind.FALSIFIED_MECHANISM
    assert by_subj["exp1_mla_prefill.compressed_cr64"].kind == FactKind.FALSIFIED_MECHANISM

    # 3. Green Context SM splits flagged as hardware-unsupported
    assert any(
        "pxb4k_green_split_8_148" in k and v.kind == FactKind.FALSIFIED_MECHANISM
        for k, v in by_subj.items()
    )

    # 4. Staleness / invalidation fingerprint checks:
    assert evaluate_fact_freshness(cr1, fp)[0] == FactFreshness.ACTIVE
    # Different accelerator arch -> excluded (`ARCH_MISMATCH`)
    assert (
        evaluate_fact_freshness(cr1, InvalidationFingerprint(gpu_arch="sail_ppu"))[0]
        == FactFreshness.ARCH_MISMATCH
    )
    # Upgraded FlashInfer or switched interconnect -> downgraded to `STALE_NEEDS_REPROBE`
    upgraded_fp = InvalidationFingerprint(
        gpu_arch="sm120",
        interconnect="pcie_pxb_dual_numa",
        watched_file_hashes={"scripts/prepare_sm120_overlay.sh": "c" * 64},
        runtime_tags={"flashinfer": "0.8.0"},
    )
    freshness, why = evaluate_fact_freshness(cr1, upgraded_fp)
    assert freshness == FactFreshness.STALE_NEEDS_REPROBE
    assert "flashinfer" in why

    # Regime seesaw deterministic extractor:
    seesaw = distill_fact_from_regime_seesaw(
        candidate_id="g0002",
        niche_key="(plane=l1_kernel,focus=splitk32_mhc)",
        primary_profile="longctx-tp8",
        primary_gain=0.1077,
        regressed_profile="short-throughput",
        regressed_gain=-0.021,
        evidence_sha256="d" * 64,
        fingerprint=fp,
    )
    assert seesaw is not None
    assert seesaw.kind == FactKind.CROSSOVER_THRESHOLD


class _DistillLoopWorkspace:
    def __init__(self, task: XEngineRSITask) -> None:
        self.task = task

    def create_candidate(self, candidate_id: str, patches: list[bytes]) -> Path:
        cdir = self.task.candidates_dir / candidate_id
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "worker/xengine_worker/models").mkdir(parents=True, exist_ok=True)
        (cdir / "worker/xengine_worker/models/deepseek_v41_sm120.py").write_text(
            "def step():\n    return 1\n", encoding="utf-8"
        )
        return cdir

    def capture_patch(self, candidate_dir: Path) -> bytes:
        return _make_diff(
            "worker/xengine_worker/models/deepseek_v41_sm120.py",
            [f"x_{candidate_dir.name.replace('-', '_')} = 1"],
        )

    def freeze_source(self, source_dir: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"frozen-tar")
        return destination


class _TwoGenScoutProposer:
    def __init__(self) -> None:
        self.calls = 0
        self.builder_prompts: list[str] = []

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self.calls += 1
        if "Optional Stage-1 Scout Probe Protocol:" in prompt:
            return (
                "EVOLITH_SCOUT_PROBE_BEGIN\n"
                "import sys, json\n"
                "out = sys.argv[sys.argv.index('--output') + 1]\n"
                "open(out, 'w').write(json.dumps({'ok': True}))\n"
                "EVOLITH_SCOUT_PROBE_END\n"
            )
        self.builder_prompts.append(prompt)
        return (
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Piecewise MLA", '
            '"niche_key": "(plane=l1_kernel,focus=mla_piecewise)", "patch_summary": "gate rows>=2048"}'
        )


class _StubScoutRemote:
    def preflight(self) -> None:
        return None

    def run_probe(self, label: str, archive_path: Path, script_path: Path, out_json: Path) -> None:
        payload = {
            "mla_sweep": {
                "T=512": {"speedup": 0.72, "cos_sim": 1.0},
                "T=1024": {"speedup": 0.88, "cos_sim": 1.0},
                "T=2048": {"speedup": 1.15, "cos_sim": 1.0},
                "T=4096": {"speedup": 1.24, "cos_sim": 1.0},
            }
        }
        out_json.write_text(json.dumps(payload), encoding="utf-8")

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        p = baseline_archive.parent / "base-screen.json"
        p.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": "in512_c1",
                            "repeat": 0,
                            "output_throughput_tok_s": 100.0,
                            "median_ttft_ms": 20.0,
                            "mean_tpot_ms": 5.0,
                            "p99_itl_ms": 6.0,
                        },
                        {
                            "label": "in512_c32",
                            "repeat": 0,
                            "output_throughput_tok_s": 800.0,
                            "median_ttft_ms": 50.0,
                            "mean_tpot_ms": 10.0,
                            "p99_itl_ms": 12.0,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        return p

    def screen(self, candidate_id: str, candidate_archive: Path, evidence_dir: Path) -> Path:
        # Screen rejected cleanly with +0.2% flat gain (no crash) -> triggers 2-strike after 2 gens!
        (evidence_dir / "screen-parity.json").write_text(
            json.dumps({"exact_token_match_rate": 1.0}), encoding="utf-8"
        )
        p = evidence_dir / "screen-metrics.json"
        p.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": "in512_c1",
                            "repeat": 0,
                            "output_throughput_tok_s": 95.0,
                            "median_ttft_ms": 20.0,
                            "mean_tpot_ms": 5.0,
                            "p99_itl_ms": 6.0,
                        },
                        {
                            "label": "in512_c32",
                            "repeat": 0,
                            "output_throughput_tok_s": 800.0,
                            "median_ttft_ms": 50.0,
                            "mean_tpot_ms": 10.0,
                            "p99_itl_ms": 12.0,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        return p


def test_apc_prefix_byte_stability_and_loop_second_order_distillation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *args: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *args: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *args, **kw: None)

    (tmp_path / "memory").mkdir(parents=True)
    (tmp_path / "memory/playbook.md").write_text(
        "## Core Laws\n1. Amdahl >= 5%.\n", encoding="utf-8"
    )
    (tmp_path / "memory/directives.md").write_text(
        "## Active Directives\n- Focus on MLA crossover.\n", encoding="utf-8"
    )

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=tmp_path / "source",
        max_generations=2,
        enable_scout_probe=True,
        enable_second_order_distillation=True,
        min_screen_gain=0.01,
    )
    # Seed an initial Epoch-0 frozen fact so we verify prefix byte-identity across Gen 1 & Gen 2
    ledger = FactLedger(task.knowledge_dir)
    ledger.append_session_facts(
        [
            DistilledFact(
                kind=FactKind.RESOURCE_CEILING,
                evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
                subject_key="pxb_ring_cap",
                scope_roots=("worker/xengine_worker",),
                summary="PXB IPC ring must stay <= 180 MiB",
                actionable_rule="Keep 2-slot PXB ring",
                evidence_sha256="e" * 64,
                fingerprint=InvalidationFingerprint(gpu_arch="sm120"),
            )
        ]
    )
    ledger.compact_epoch()

    static_before = load_memory_ring(
        tmp_path,
        allowed_roots=task.allowed_roots,
        hardware_arch="sm120",
        knowledge_dir=task.knowledge_dir,
    )
    assert "[Epoch-Frozen Distilled FactLedger (Epoch 1)]" in static_before
    assert load_session_knowledge_delta(task.knowledge_dir, hardware_arch="sm120") == ""

    proposer = _TwoGenScoutProposer()
    archive = XEngineArchive(task.state_dir / "archive.sqlite3")
    loop = XEngineRSILoop(
        task,
        workspace=_DistillLoopWorkspace(task),
        archive=archive,
        proposer=proposer,
        remote=_StubScoutRemote(),
    )
    statuses = loop.run()
    assert statuses == [CandidateStatus.SCREEN_REJECTED, CandidateStatus.SCREEN_REJECTED]

    # Verify Gen 1 & Gen 2 builder prompts received the newly distilled `T >= 2048` crossover in Tail Delta,
    # AND that the entire `static_before` Memory Ring block stayed 100% byte-identical in both prompts!
    assert len(proposer.builder_prompts) == 2
    gen1_prompt, gen2_prompt = proposer.builder_prompts
    static_end_marker = "[Intra-Session Newly Distilled Hardware/Regime Facts (Tail Delta)]"
    assert static_before in gen1_prompt and static_before in gen2_prompt
    assert static_end_marker in gen1_prompt and static_end_marker in gen2_prompt
    assert "T >= 2048" in gen2_prompt
    assert gen2_prompt.index("Epoch-Frozen Distilled FactLedger") < gen2_prompt.index(
        "Intra-Session Newly Distilled"
    ) < gen2_prompt.index("AIDE^2 Compressed Lineage Memory")

    # Verify post-campaign compaction graduated the new crossover into Epoch 2 frozen snapshot!
    snap_after = ledger.load_frozen_snapshot()
    assert snap_after.epoch == 2
    assert any("T >= 2048" in f.actionable_rule for f in snap_after.facts)
    assert ledger.load_session_deltas() == []
    assert (task.state_dir / "evening-gate-promotion-report.json").is_file()
    assert (task.state_dir / "knowledge-compaction-report.json").is_file()

    # Verify `evolith xengine-distill` CLI command
    runner = CliRunner()
    repo_r7 = (
        Path(__file__).resolve().parents[1]
        / "docs/benchmarks/sm120_6000d_rsi_20261127/round7_stage1_prefill_green_ctx_scout.json"
    )
    cli_state = tmp_path / "cli-state"
    res = runner.invoke(
        app,
        [
            "xengine-distill",
            "--state-dir",
            str(cli_state),
            "--scout-json",
            str(repo_r7),
            "--arch",
            "sm120",
            "--compact-epoch",
        ],
    )
    assert res.exit_code == 0, res.stdout
    cli_payload = json.loads(res.stdout)
    assert cli_payload["frozen_fact_count"] >= 3
    assert cli_payload["session_delta_count"] == 0


def test_slice3_gpu_hour_empirical_roi_campaign_ranking_and_near_miss_bonus() -> None:
    from evolith.xengine.campaigns import (
        WorkloadBottleneckObservation,
        list_campaigns,
        select_campaign,
        summarize_archive_outcomes,
    )

    campaigns = list_campaigns()
    c_dev = campaigns[0]  # t1-1-device-decode
    c_bkt = campaigns[1]  # t1-2-dispatch-buckets
    c_chk = campaigns[2]  # t1-3-chunked-prefill

    tied_obs = [
        WorkloadBottleneckObservation("device_decode", 0.40, "decode trace"),
        WorkloadBottleneckObservation("dispatch_buckets", 0.40, "bucket trace"),
        WorkloadBottleneckObservation("chunked_prefill", 0.40, "prefill trace"),
    ]

    # 1. GPU-hour efficiency tie-breaker: `c_bkt` achieved +5% at 0.8 GPU-h/trial vs `c_dev` at 6.0 GPU-h/trial
    rows = [
        {
            "niche_key": c_dev.primary_niche_key,
            "status": "accepted",
            "geomean_gain": 0.05,
            "gpu_hours": 6.0,
        },
        {
            "niche_key": c_dev.primary_niche_key,
            "status": "verify_rejected",
            "geomean_gain": 0.002,
            "gpu_hours": 6.0,
        },
        {
            "niche_key": c_bkt.primary_niche_key,
            "status": "accepted",
            "geomean_gain": 0.05,
            "gpu_hours": 0.8,
        },
        {
            "niche_key": c_bkt.primary_niche_key,
            "status": "verify_rejected",
            "geomean_gain": 0.002,
            "gpu_hours": 0.8,
        },
    ]
    outcomes = summarize_archive_outcomes(rows)
    dec = select_campaign("auto", observations=tied_obs, archive_outcomes=outcomes)
    assert dec.selected == c_bkt

    # 2. Near-miss stepping-stone preservation: `c_chk` with +2.88% near-miss gets positive boost (> 0)
    near_miss_rows = [
        {
            "niche_key": c_chk.primary_niche_key,
            "status": "verify_rejected",
            "geomean_gain": 0.0288,
            "gpu_hours": 1.5,
        },
        {
            "niche_key": c_chk.primary_niche_key,
            "status": "screen_rejected",
            "geomean_gain": 0.0,
            "gpu_hours": 0.5,
        },
    ]
    nm_outcomes = summarize_archive_outcomes(near_miss_rows)
    assert nm_outcomes[c_chk.primary_niche_key].near_misses == 1
    nm_dec = select_campaign("auto", observations=tied_obs, archive_outcomes=nm_outcomes)
    assert nm_dec.selected == c_chk
    assert nm_dec.ranked_candidates[0]["archive_adjustment"] > 0.0

    # 3. Ring-2 `falsified_niches` feedback demotes empirically exhausted niche
    falsified_dec = select_campaign(
        "auto",
        observations=tied_obs[:2],
        falsified_niches={c_dev.primary_niche_key},
    )
    assert falsified_dec.selected == c_bkt


def test_slice3_envelope_gap_capability_unlock_rfc_synthesis_and_cli(tmp_path: Path) -> None:
    from evolith.core.envelope import (
        EnvelopeGap,
        EnvelopeGapCategory,
        synthesize_capability_unlock_rfcs,
    )
    from evolith.models import EvolutionPlane

    state_dir = tmp_path / "state"
    archive = XEngineArchive(state_dir / "archive.sqlite3")

    # Negative control 1: single hit (< min_hits=2) ignored
    archive.record_envelope_gap(
        EnvelopeGap(
            candidate_id="g0001",
            category=EnvelopeGapCategory.NATIVE_EXTENSION_RELOAD_LIMIT,
            blocked_by_boundary="libevo_abi",
            attempted_optimization="ABI change",
            observed_bottleneck_share=0.30,
        )
    )
    # Negative control 2: low-Amdahl distraction (< 8% share) ignored even with 3 hits
    for i in range(3):
        archive.record_envelope_gap(
            EnvelopeGap(
                candidate_id=f"g-low-{i}",
                category=EnvelopeGapCategory.PINNED_CONTRACT_BOUNDARY,
                blocked_by_boundary="minor_header.rs",
                attempted_optimization="Tiny metadata tweak",
                observed_bottleneck_share=0.03,
            )
        )

    # Positive 1: Pinned wire contract hit twice at 22% share
    for cid in ("g0010", "g0011"):
        archive.record_envelope_gap(
            EnvelopeGap(
                candidate_id=cid,
                plane=EvolutionPlane.L2_SCHEDULER,
                category=EnvelopeGapCategory.PINNED_CONTRACT_BOUNDARY,
                blocked_by_boundary="crates/xe-wire/src/lib.rs",
                attempted_optimization="Add draft confidence slot to StepResultSlot",
                observed_bottleneck_share=0.22,
                files_involved=("crates/xe-wire/src/lib.rs",),
            )
        )

    # Positive 2: Unsupported high-share SM120 operator hit 3 times at 68% share -> top RFC!
    for cid in ("g0020", "g0021", "g0022"):
        archive.record_envelope_gap(
            EnvelopeGap(
                candidate_id=cid,
                plane=EvolutionPlane.L1_KERNEL,
                category=EnvelopeGapCategory.UNSUPPORTED_BOTTLENECK_OP,
                blocked_by_boundary="sm120_w4a8_nvfp4",
                attempted_optimization="Small-batch M<=16 NVFP4 decode MoE GEMV",
                observed_bottleneck_share=0.68,
            )
        )

    rfcs = synthesize_capability_unlock_rfcs(archive.list_envelope_gaps())
    assert len(rfcs) == 2
    assert rfcs[0].blocked_by_boundary == "sm120_w4a8_nvfp4"
    assert rfcs[0].hit_count == 3
    assert rfcs[1].blocked_by_boundary == "crates/xe-wire/src/lib.rs"
    assert rfcs[1].involved_files == ("crates/xe-wire/src/lib.rs",)
    archive.close()

    runner = CliRunner()
    res = runner.invoke(app, ["xengine-distill", "--state-dir", str(state_dir)])
    assert res.exit_code == 0, res.stdout
    out = json.loads(res.stdout)
    assert len(out["capability_unlock_rfcs"]) == 2
    assert (state_dir / "capability-unlock-rfcs.json").is_file()


def test_distilled_fact_v2_constructive_contention_topology_privacy_and_subtractive_gc(
    tmp_path: Path,
) -> None:
    from evolith.core.knowledge_packs import (
        export_facts_to_knowledge_pack,
        load_knowledge_pack_facts,
    )

    fp_tp8 = InvalidationFingerprint(gpu_arch="sm120", topology_key="pp1_tp8")
    fp_pp2 = InvalidationFingerprint(gpu_arch="sm120", topology_key="pp2_tp4")

    # 1. Topology-keyed facts on the same subject do NOT overwrite each other!
    f_tp8 = DistilledFact(
        kind=FactKind.CONSTRUCTIVE_RECIPE,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="shm_v5.ring_config",
        summary="TP=8 uses cross-NUMA 2-slot BFP7",
        actionable_rule="Keep 2-slot ring on TP=8",
        evidence_sha256="1" * 64,
        fingerprint=fp_tp8,
    )
    f_pp2 = DistilledFact(
        kind=FactKind.CONSTRUCTIVE_RECIPE,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="shm_v5.ring_config",
        summary="PP=2xTP=4 uses intra-socket world_size=4 BFP7",
        actionable_rule="Enable world_size=4 SHM ring per NUMA socket",
        evidence_sha256="2" * 64,
        fingerprint=fp_pp2,
    )
    assert f_tp8.fact_id != f_pp2.fact_id
    assert evaluate_fact_freshness(f_tp8, fp_pp2)[0] == FactFreshness.STALE_NEEDS_REPROBE

    # 2. MULTI_OP_CONTENTION enforces non-empty `co_resident_subjects` (`[Evolith-KDG-05]`)
    with pytest.raises(ValueError, match=r"\[Evolith-KDG-05\]"):
        DistilledFact(
            kind=FactKind.MULTI_OP_CONTENTION,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="shm_v5.m32",
            summary="Contention without peer",
            actionable_rule="Avoid contention",
            evidence_sha256="3" * 64,
            fingerprint=fp_tp8,
        )

    cont = DistilledFact(
        kind=FactKind.MULTI_OP_CONTENTION,
        evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
        subject_key="scout_unsupported.exp3_green_ctx_sm_split.pxb4k_green_split_8_148",
        co_resident_subjects=("tp_moe_dynamic_launch",),
        summary="Green Context split collides with persistent MoE",
        actionable_rule="Use single-stream PDL",
        evidence_sha256="4" * 64,
        fingerprint=fp_tp8,
    )

    # 3. `[Evolith-Priv-01]` blocks private host paths and intranet IPs at construction time
    priv_ip = ".".join(["192", "168", "1", "42"])
    with pytest.raises(ValueError, match=r"\[Evolith-Priv-01\]"):
        DistilledFact(
            kind=FactKind.RESOURCE_CEILING,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="bad_priv",
            summary=f"Failed connecting to {priv_ip} on worker",
            actionable_rule="Fix host",
            evidence_sha256="5" * 64,
            fingerprint=fp_tp8,
        )

    # 4. Subtractive GC prunes facts superseded by promoted Ring-1 guards via `superseded_subjects`
    ledger = FactLedger(tmp_path / "knowledge")
    ledger.append_session_facts([f_tp8, f_pp2, cont])
    comp = ledger.compact_epoch(
        superseded_subjects=("scout_unsupported.exp3_green_ctx_sm_split.pxb4k_green_split_8_148",)
    )
    assert comp.pruned_by_promoted_guards == 1
    assert comp.final_frozen_count == 2

    pack_dir = tmp_path / "knowledge_packs" / "nvidia_sm120"
    export_facts_to_knowledge_pack(ledger.load_frozen_snapshot().facts, pack_dir)
    loaded = load_knowledge_pack_facts(tmp_path, hardware_arch="sm120")
    assert len(loaded) == 2
    assert [x.fact_id for x in loaded] == sorted(x.fact_id for x in loaded)


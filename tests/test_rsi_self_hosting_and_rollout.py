"""End-to-end & failure-injection tests for Issue #208 (INF-4 attestation, rollout/rollback, proposer_sessions, CLI)."""

from __future__ import annotations

import json
import stat
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from evolith.cli import app
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.loop import XEngineRSILoop
from evolith.xengine.meta_eval import build_harness_roi_report, build_rsi_flywheel_summary
from evolith.xengine.profiling import PhaseSlice, StepPhaseMap
from evolith.xengine.proposer import OpenAICompatibleProposer, build_proposer
from evolith.xengine.self_host_rollout import (
    CanaryProbeResult,
    HttpCanaryCommandDriver,
    SelfHostRolloutConfig,
    SelfHostRolloutHaltedError,
    SelfHostRolloutReceipt,
    execute_controlled_self_host_rollout,
    verify_and_record_rollout_recovery,
)
from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
    engine_versions_match,
    evaluate_self_hosting_flywheel,
    extract_proposer_attestation_from_http,
    is_external_commercial_api_base,
    is_valid_commit_sha,
    is_valid_image_digest,
    is_valid_instance_id,
)
from evolith.xengine.task import CandidateStatus, XEngineRSITask
from evolith.xengine.tree_search import AutoComposeTarget, TreeBranchKind, TreeBranchPlan


def _init_mini_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@evolith.local"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Evolith Test"], cwd=repo, check=True)
    for rel, body in (
        ("worker/xengine_worker/models/deepseek_v41_sm120.py", "STEP_TUNE = 1\n"),
        ("worker/xengine_worker/runtime_loop.py", "LOOP_TUNE = 1\n"),
    ):
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "baseline"], cwd=repo, check=True, capture_output=True)
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True
    ).strip()


# ---------------------------------------------------------------------------
# P1-3: Strict commit_sha / image_digest / instance_id + conflict & XEngine#129
# ---------------------------------------------------------------------------


def test_p1_strict_identity_validation_rejects_placeholders_missing_instance_and_conflicts() -> None:
    assert is_external_commercial_api_base("https://api.openai.com/v1") is True
    assert is_external_commercial_api_base("https://api.deepseek.com/v1") is True
    assert is_external_commercial_api_base("http://127.0.0.1:8080/v1") is False

    # Valid vs invalid commit SHAs & OCI digests & instance IDs.
    assert is_valid_commit_sha("abc1234") is True
    assert is_valid_commit_sha("unknown") is False
    assert is_valid_commit_sha("0000000") is False
    assert is_valid_commit_sha("dev") is False
    assert is_valid_commit_sha("abc") is False
    valid_digest = "sha256:" + "a1" * 32
    assert is_valid_image_digest(valid_digest) is True
    assert is_valid_image_digest("sha256:" + "0" * 64) is False
    assert is_valid_image_digest("sha256:short") is False
    assert is_valid_instance_id("xe-replica-01") is True
    assert is_valid_instance_id("") is False
    assert is_valid_instance_id("unknown") is False
    assert is_valid_instance_id("localhost") is False
    assert is_valid_instance_id("10.0.0.5") is False
    assert is_valid_instance_id("http://host/path") is False

    # Issue #208 reproduced bug #3: XEngine + commit="unknown" + missing instance_id -> unverified!
    placeholder_att = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        headers={"X-Evolith-Engine": "xengine", "X-XEngine-Commit": "unknown"},
        response_body={"usage": {"completion_tokens": 50}},
        propose_wall_s=1.0,
    )
    assert placeholder_att.is_verified_self_hosted is False
    assert "commit_sha" in placeholder_att.attestation_error
    assert "instance_id" in placeholder_att.attestation_error

    # Valid SHA without instance_id -> still unverified!
    no_inst_att = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        headers={"X-Evolith-Engine": "xengine", "X-XEngine-Commit": "deadbeef1234"},
        response_body={"usage": {"completion_tokens": 50}},
        propose_wall_s=1.0,
    )
    assert no_inst_att.is_verified_self_hosted is False

    # Spoofed headers from external commercial API -> unverified!
    spoofed = extract_proposer_attestation_from_http(
        proposer_backend="openai",
        api_base="https://api.openai.com/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Commit": "deadbeef1234",
            "X-XEngine-Instance-Id": "xe-replica-01",
        },
        response_body={"usage": {"completion_tokens": 120}},
        propose_wall_s=1.0,
    )
    assert spoofed.is_verified_self_hosted is False

    # Conflicting header vs body SHA -> conflict, unverified!
    conflict_att = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Commit": "aaaa1111",
            "X-XEngine-Instance-Id": "xe-replica-01",
        },
        response_body={
            "xengine_meta": {
                "engine": "xengine",
                "commit_sha": "bbbb2222",
                "instance_id": "xe-replica-01",
            },
            "usage": {"completion_tokens": 64},
        },
        propose_wall_s=1.0,
    )
    assert conflict_att.attestation_conflict is True
    assert conflict_att.is_verified_self_hosted is False

    # XEngine#129: Independent /version probe MUST NOT backfill missing inline inference identity!
    no_backfill = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        headers={},
        response_body={"choices": [{"message": {"content": "ok"}}]},
        probe_payload={
            "engine": "xengine",
            "commit_sha": "feedface9999",
            "instance_id": "xe-replica-01",
        },
        propose_wall_s=1.0,
    )
    assert no_backfill.is_verified_self_hosted is False

    # XEngine#129: Independent /version probe returning a DIFFERENT replica triggers conflict!
    cross_replica = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Commit": "feedface9999",
            "X-XEngine-Instance-Id": "xe-replica-01",
        },
        response_body={"choices": [{"message": {"content": "ok"}}]},
        probe_payload={
            "engine": "xengine",
            "commit_sha": "feedface9999",
            "instance_id": "xe-replica-02",
        },
        propose_wall_s=1.0,
    )
    assert cross_replica.attestation_conflict is True
    assert cross_replica.is_verified_self_hosted is False

    # Valid inline OCI digest + instance_id succeeds!
    valid_digest_att = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Image-Digest": valid_digest,
            "X-XEngine-Instance-Id": "xe-replica-01",
            "X-XEngine-Version-Status": "verified",
            "X-TTFT-Ms": "18.5",
        },
        response_body={"usage": {"completion_tokens": 300, "prompt_tokens": 1200}},
        propose_wall_s=2.0,
    )
    assert valid_digest_att.is_verified_self_hosted is True
    assert valid_digest_att.engine_version_id == valid_digest
    assert valid_digest_att.decode_tok_s == 150.0
    assert valid_digest_att.ttft_ms == 18.5

    # XEngine#130 cross-repo contract: sha512:<128hex> digest-only + opaque xe-<32hex> instance_id!
    valid_sha512 = "sha512:" + "b2" * 64
    assert is_valid_image_digest(valid_sha512) is True
    assert is_valid_image_digest("sha512:" + "0" * 128) is False
    assert is_valid_image_digest(f"registry.internal/xengine@{valid_sha512}") is False
    assert engine_versions_match(valid_sha512, valid_sha512.upper()) is True

    xengine130_sha512_att = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:43537/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Image-Digest": valid_sha512,
            "X-XEngine-Instance-Id": "xe-0123456789abcdef0123456789abcdef",
            "X-XEngine-Version-Status": "verified",
        },
        response_body={"choices": [{"message": {"content": "ok"}}]},
        propose_wall_s=0.5,
    )
    assert xengine130_sha512_att.is_verified_self_hosted is True
    assert xengine130_sha512_att.engine_version_id == valid_sha512

    # XEngine#130 version_status="unverifiable" MUST fail closed even if a digest header is present!
    unverifiable_att = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:43537/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Image-Digest": valid_sha512,
            "X-XEngine-Instance-Id": "xe-0123456789abcdef0123456789abcdef",
            "X-XEngine-Version-Status": "unverifiable",
        },
        response_body={"choices": [{"message": {"content": "ok"}}]},
        propose_wall_s=0.5,
    )
    assert unverifiable_att.is_verified_self_hosted is False

    # Standalone GET /version probe matching XEngine#130 payload with verifiable=false fails closed!
    probe_unverifiable = extract_proposer_attestation_from_http(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:43537/v1",
        headers={
            "X-Evolith-Engine": "xengine",
            "X-XEngine-Instance-Id": "xe-0123456789abcdef0123456789abcdef",
            "X-XEngine-Version-Status": "unverifiable",
        },
        probe_payload={
            "engine": "xengine",
            "instance_id": "xe-0123456789abcdef0123456789abcdef",
            "verifiable": False,
            "version_status": "unverifiable",
        },
    )
    assert probe_unverifiable.is_verified_self_hosted is False


def test_p0_1_openai_proposer_requires_inline_attestation_and_records_failed_calls(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    sha = _init_mini_repo(repo)
    rel = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir=tmp_path / "state",
        baseline_sha=sha,
        allowed_roots=(rel,),
        proposer_backend="xengine",
        proposer_api_base="http://127.0.0.1:8123/v1",
        proposer_model="DeepSeek-V4.1-Flash",
    )
    assert isinstance(build_proposer(task), OpenAICompatibleProposer)

    def inline_handler(request: httpx.Request) -> httpx.Response:
        completion = (
            f"FILE: {rel}\n"
            "<<<<<<< SEARCH\n"
            "STEP_TUNE = 1\n"
            "=======\n"
            "STEP_TUNE = 2\n"
            ">>>>>>> REPLACE\n"
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "tune", "niche_key": "n1", "patch_summary": "1->2"}\n'
        )
        return httpx.Response(
            200,
            headers={
                "X-Evolith-Engine": "xengine",
                "X-XEngine-Commit": "feedface9999",
                "X-XEngine-Instance-Id": "xe-replica-01",
            },
            json={
                "choices": [{"message": {"content": completion}}],
                "usage": {"completion_tokens": 200, "prompt_tokens": 800},
                "timings": {"ttft_ms": 14.2, "decode_tok_s": 162.5},
            },
        )

    proposer = OpenAICompatibleProposer(task, transport=httpx.MockTransport(inline_handler))
    ev_dir = tmp_path / "ev"
    proposer.propose(repo, "Optimize STEP_TUNE", ev_dir)

    assert proposer.last_attestation is not None
    assert proposer.last_attestation.is_verified_self_hosted is True
    assert proposer.last_attestation.engine_commit_sha == "feedface9999"
    assert proposer.last_attestation.engine_instance_id == "xe-replica-01"
    assert proposer.last_attestation.decode_tok_s == 162.5
    assert proposer.last_attestation.ttft_ms == 14.2
    saved = ProposerSessionAttestation.model_validate_json(
        (ev_dir / "proposer-telemetry.json").read_text(encoding="utf-8")
    )
    assert saved.is_verified_self_hosted is True


# ---------------------------------------------------------------------------
# P0-1 & P0-2: Rollout post-switch verification, rollback_failed, and loop halt
# ---------------------------------------------------------------------------


class _FakeRolloutDriver:
    def __init__(
        self,
        *,
        incumbent_sha: str,
        incumbent_base: str = "http://127.0.0.1:8080/v1",
        candidate_base: str = "http://127.0.0.1:8081/v1",
        cand_outputs: tuple[str, ...] = ("42", "EVOLITH_CANARY_OK"),
        post_switch_outputs: tuple[str, ...] | None = None,
        cand_latency_s: float = 0.08,
        cand_tok_s: float = 180.0,
        cand_sha_override: str | None = None,
        post_switch_sha_override: str | None = None,
        post_switch_fail: bool = False,
        post_switch_timeout: bool = False,
        rollback_raises: Exception | None = None,
        rollback_sha_override: str | None = None,
        rollback_outputs_override: tuple[str, ...] | None = None,
    ) -> None:
        self.incumbent_sha = incumbent_sha
        self.incumbent_base = incumbent_base
        self.candidate_base = candidate_base
        self.cand_outputs = cand_outputs
        self.post_switch_outputs = post_switch_outputs
        self.cand_latency_s = cand_latency_s
        self.cand_tok_s = cand_tok_s
        self.cand_sha_override = cand_sha_override
        self.post_switch_sha_override = post_switch_sha_override
        self.post_switch_fail = post_switch_fail
        self.post_switch_timeout = post_switch_timeout
        self.rollback_raises = rollback_raises
        self.rollback_sha_override = rollback_sha_override
        self.rollback_outputs_override = rollback_outputs_override
        self.active_sha = incumbent_sha
        self.active_base = incumbent_base
        self.deployed_sha = ""
        self.deploy_calls = 0
        self.switch_calls = 0
        self.switched = False
        self.rolled_back = False
        self.baseline_probe_sha_override: str | None = None

    def current_attestation(self) -> ProposerSessionAttestation:
        is_dig = is_valid_image_digest(self.active_sha)
        return ProposerSessionAttestation(
            proposer_backend="xengine",
            api_base=self.active_base,
            serving_engine="xengine",
            engine_commit_sha="" if is_dig else self.active_sha,
            engine_image_digest=self.active_sha if is_dig else "",
            engine_instance_id="xe-incumbent-01",
            endpoint_verified=True,
            decode_tok_s=120.0,
        )

    def deploy_candidate(self, *, branch_name: str, commit_sha: str, candidate_id: str) -> str:
        self.deploy_calls += 1
        self.deployed_sha = commit_sha
        if self.active_base == self.candidate_base:
            return self.candidate_base.replace(":8081", ":8082")
        return self.candidate_base

    def probe_canary(self, api_base: str, prompts: Sequence[str]) -> CanaryProbeResult:
        if api_base == self.active_base and not self.switched:
            base_ver = self.baseline_probe_sha_override or self.active_sha
            is_dig = is_valid_image_digest(base_ver)
            return CanaryProbeResult(
                ok=True,
                api_base=api_base,
                attestation=ProposerSessionAttestation(
                    proposer_backend="xengine",
                    api_base=api_base,
                    serving_engine="xengine",
                    engine_commit_sha="" if is_dig else base_ver,
                    engine_image_digest=base_ver if is_dig else "",
                    engine_instance_id="xe-incumbent-01",
                    endpoint_verified=True,
                    decode_tok_s=120.0,
                ),
                outputs=("42", "EVOLITH_CANARY_OK")[: len(prompts)],
                mean_latency_s=0.10,
                decode_tok_s=120.0,
                ttft_ms=20.0,
            )
        if self.switched:
            if self.post_switch_timeout:
                raise TimeoutError("post-switch canary timed out")
            if self.post_switch_fail:
                return CanaryProbeResult(ok=False, api_base=api_base, error="post-switch health timeout")
            outs = (
                self.post_switch_outputs[: len(prompts)]
                if self.post_switch_outputs is not None
                else self.cand_outputs[: len(prompts)]
            )
            sha = (
                self.post_switch_sha_override
                if self.post_switch_sha_override is not None
                else (self.cand_sha_override if self.cand_sha_override is not None else self.deployed_sha)
            )
            is_dig = is_valid_image_digest(sha)
            self.switched = False
            return CanaryProbeResult(
                ok=True,
                api_base=api_base,
                attestation=ProposerSessionAttestation(
                    proposer_backend="xengine",
                    api_base=api_base,
                    serving_engine="xengine",
                    engine_commit_sha="" if is_dig else sha,
                    engine_image_digest=sha if is_dig else "",
                    engine_instance_id="xe-cand-01",
                    endpoint_verified=True,
                    decode_tok_s=self.cand_tok_s,
                ),
                outputs=outs,
                mean_latency_s=self.cand_latency_s,
                decode_tok_s=self.cand_tok_s,
                ttft_ms=15.0,
            )
        sha = self.cand_sha_override if self.cand_sha_override is not None else self.deployed_sha
        is_dig = is_valid_image_digest(sha)
        return CanaryProbeResult(
            ok=True,
            api_base=api_base,
            attestation=ProposerSessionAttestation(
                proposer_backend="xengine",
                api_base=api_base,
                serving_engine="xengine",
                engine_commit_sha="" if is_dig else sha,
                engine_image_digest=sha if is_dig else "",
                engine_instance_id="xe-cand-01",
                endpoint_verified=True,
                decode_tok_s=self.cand_tok_s,
            ),
            outputs=self.cand_outputs[: len(prompts)],
            mean_latency_s=self.cand_latency_s,
            decode_tok_s=self.cand_tok_s,
            ttft_ms=15.0,
        )

    def switch_traffic(self, *, target_api_base: str, commit_sha: str, candidate_id: str) -> str:
        self.switch_calls += 1
        self.switched = True
        self.active_base = target_api_base
        self.active_sha = commit_sha
        return target_api_base

    def rollback(
        self,
        *,
        previous_commit_sha: str,
        previous_api_base: str,
        reason: str,
    ) -> CanaryProbeResult:
        if self.rollback_raises is not None:
            # Driver remains stuck on candidate B!
            raise self.rollback_raises
        self.rolled_back = True
        self.switched = False
        eff_sha = self.rollback_sha_override or previous_commit_sha
        self.active_sha = eff_sha
        self.active_base = previous_api_base
        return CanaryProbeResult(
            ok=True,
            api_base=previous_api_base,
            attestation=ProposerSessionAttestation(
                proposer_backend="xengine",
                api_base=previous_api_base,
                serving_engine="xengine",
                engine_commit_sha=eff_sha,
                engine_instance_id="xe-incumbent-01",
                endpoint_verified=True,
            ),
            outputs=(
                self.rollback_outputs_override
                if self.rollback_outputs_override is not None
                else ("42", "EVOLITH_CANARY_OK")
            ),
            mean_latency_s=0.10,
        )


def test_p0_rollout_issue208_failure_injections(tmp_path: Path) -> None:
    # 1. Disabled by default: never touches driver.
    driver = _FakeRolloutDriver(incumbent_sha="aaaa1111")
    skipped = execute_controlled_self_host_rollout(
        candidate_id="g0001-a",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-a",
        target_commit_sha="bbbb2222",
        driver=driver,
        config=SelfHostRolloutConfig(enabled=False),
    )
    assert skipped.status == "skipped_disabled"
    assert driver.deployed_sha == ""

    # 2. Issue #208 bug #1: Post-switch probe fails AND rollback raises -> rollback_failed, active empty!
    rb_exc_driver = _FakeRolloutDriver(
        incumbent_sha="aaaa1111",
        post_switch_fail=True,
        rollback_raises=RuntimeError("rollback daemon unreachable"),
    )
    res_exc = execute_controlled_self_host_rollout(
        candidate_id="g0001-rbexc",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-rbexc",
        target_commit_sha="bbbb2222",
        driver=rb_exc_driver,
        config=SelfHostRolloutConfig(enabled=True),
        evidence_dir=tmp_path / "ev-rbexc",
    )
    assert res_exc.status == "rollback_failed"
    assert res_exc.rollback_executed is True
    assert res_exc.rollback_verified is False
    assert res_exc.active_commit_sha == ""
    assert res_exc.active_api_base == ""
    # Confirm simulated driver is still stuck on B, so receipt did NOT falsely claim A.
    assert rb_exc_driver.active_sha == "bbbb2222"

    # 3. Post-switch timeout + rollback timeout -> rollback_failed, active empty!
    rb_to_driver = _FakeRolloutDriver(
        incumbent_sha="aaaa1111",
        post_switch_timeout=True,
        rollback_raises=TimeoutError("rollback timed out"),
    )
    res_to = execute_controlled_self_host_rollout(
        candidate_id="g0001-rbto",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-rbto",
        target_commit_sha="bbbb2222",
        driver=rb_to_driver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_to.status == "rollback_failed"
    assert res_to.active_commit_sha == ""

    # 4. Rollback succeeds without exception, but still serves B -> rollback_failed!
    rb_wrong_ver = _FakeRolloutDriver(
        incumbent_sha="aaaa1111",
        post_switch_fail=True,
        rollback_sha_override="bbbb2222",
    )
    res_wrong_ver = execute_controlled_self_host_rollout(
        candidate_id="g0001-rbver",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-rbver",
        target_commit_sha="bbbb2222",
        driver=rb_wrong_ver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_wrong_ver.status == "rollback_failed"
    assert res_wrong_ver.active_commit_sha == ""

    # 5. Rollback restores version A, but answers wrong -> rollback_failed!
    rb_wrong_ans = _FakeRolloutDriver(
        incumbent_sha="aaaa1111",
        post_switch_fail=True,
        rollback_outputs_override=("wrong", "EVOLITH_CANARY_OK"),
    )
    res_wrong_ans = execute_controlled_self_host_rollout(
        candidate_id="g0001-rbans",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-rbans",
        target_commit_sha="bbbb2222",
        driver=rb_wrong_ans,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_wrong_ans.status == "rollback_failed"
    assert res_wrong_ans.rollback_parity_rate == 0.5
    assert res_wrong_ans.active_commit_sha == ""

    # 6. Issue #208 bug #2: Pre-switch answer is "42", post-switch version is B but answer is "wrong" -> rollback!
    post_drift_driver = _FakeRolloutDriver(
        incumbent_sha="aaaa1111",
        cand_outputs=("42", "EVOLITH_CANARY_OK"),
        post_switch_outputs=("wrong", "EVOLITH_CANARY_OK"),
    )
    res_drift = execute_controlled_self_host_rollout(
        candidate_id="g0001-postdrift",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-postdrift",
        target_commit_sha="bbbb2222",
        driver=post_drift_driver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_drift.status == "rolled_back"
    assert res_drift.canary_parity_rate == 1.0
    assert res_drift.post_switch_parity_rate == 0.5
    assert res_drift.rollback_verified is True
    assert res_drift.rollback_parity_rate == 1.0
    assert res_drift.active_commit_sha == "aaaa1111"
    assert any("Evolith-Rollout-16" in r for r in res_drift.reasons)

    # 7. Happy path rolls out and checks all post-switch prompts!
    ok_driver = _FakeRolloutDriver(incumbent_sha="aaaa1111")
    ok_ev = tmp_path / "ev-ok"
    ok = execute_controlled_self_host_rollout(
        candidate_id="g0001-win",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-win",
        target_commit_sha="bbbb2222",
        driver=ok_driver,
        config=SelfHostRolloutConfig(enabled=True),
        evidence_dir=ok_ev,
    )
    assert ok.status == "rolled_out"
    assert ok.active_commit_sha == "bbbb2222"
    assert ok.canary_parity_rate == 1.0
    assert ok.post_switch_parity_rate == 1.0
    assert ok.canary_speedup_ratio == 1.5
    assert (ok_ev / "self-host-rollout-receipt.json").is_file()

    # 8. Codex review #2: Baseline identity mismatch (current=aaaa1111 vs baseline_probe=cccc3333)
    # MUST block BEFORE deploy_candidate/switch_traffic (0 calls)!
    mismatch_base = _FakeRolloutDriver(incumbent_sha="aaaa1111")
    mismatch_base.baseline_probe_sha_override = "cccc3333"
    res_mismatch = execute_controlled_self_host_rollout(
        candidate_id="g0001-mismatch",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-mismatch",
        target_commit_sha="bbbb2222",
        driver=mismatch_base,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_mismatch.status == "blocked_fail_closed"
    assert any("Evolith-Rollout-06b" in r for r in res_mismatch.reasons)
    assert mismatch_base.deploy_calls == 0
    assert mismatch_base.switch_calls == 0

    # 9. Codex review #3 & re-review #1: Disabling parity OR version match MUST be unrepresentable!
    with pytest.raises(ValidationError):
        SelfHostRolloutConfig.model_validate(
            {"enabled": True, "require_canary_greedy_parity": False}
        )
    with pytest.raises(ValidationError):
        SelfHostRolloutConfig.model_validate(
            {"enabled": True, "require_engine_sha_match": False}
        )

    # Candidate wrong version (cccc3333 != bbbb2222) with exact outputs -> rolled_back!
    wrong_cand_ver = _FakeRolloutDriver(incumbent_sha="aaaa1111", cand_sha_override="cccc3333")
    res_wrong_cand_ver = execute_controlled_self_host_rollout(
        candidate_id="g0001-wrongver-cand",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-wrongver-cand",
        target_commit_sha="bbbb2222",
        driver=wrong_cand_ver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_wrong_cand_ver.status == "rolled_back"
    assert res_wrong_cand_ver.active_commit_sha == "aaaa1111"
    assert any("Evolith-Rollout-11" in r for r in res_wrong_cand_ver.reasons)

    # Post-switch wrong version (pre-switch=bbbb2222, post-switch=cccc3333) -> rolled_back!
    wrong_post_ver = _FakeRolloutDriver(
        incumbent_sha="aaaa1111", post_switch_sha_override="cccc3333"
    )
    res_wrong_post_ver = execute_controlled_self_host_rollout(
        candidate_id="g0001-wrongver-post",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-wrongver-post",
        target_commit_sha="bbbb2222",
        driver=wrong_post_ver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_wrong_post_ver.status == "rolled_back"
    assert res_wrong_post_ver.active_commit_sha == "aaaa1111"
    assert any("Evolith-Rollout-15" in r for r in res_wrong_post_ver.reasons)

    # 10. Codex re-review #2: Endpoint B recovery MUST NOT mask unresolved rollback_failed on endpoint A!
    with XEngineArchive(tmp_path / "multi-ep.sqlite3") as ep_archive:
        ep_a = "http://127.0.0.1:8080/v1"
        ep_b = "http://127.0.0.1:9090/v1"
        ep_archive.record_self_host_rollout(
            SelfHostRolloutReceipt(
                candidate_id="g0001-a-fail",
                branch_name="evolith/accepted-g0001-a-fail",
                target_commit_sha="bbbb2222",
                previous_commit_sha="aaaa1111",
                previous_api_base=ep_a,
                candidate_api_base="http://127.0.0.1:8081/v1",
                status="rollback_failed",
                rollback_executed=True,
                rollback_verified=False,
                reasons=("rollback failed on endpoint A",),
            )
        )
        ep_archive.record_self_host_rollout(
            SelfHostRolloutReceipt(
                candidate_id="recovery-b",
                branch_name="",
                target_commit_sha="dddd4444",
                previous_commit_sha="dddd4444",
                previous_api_base=ep_b,
                active_api_base=ep_b,
                active_commit_sha="dddd4444",
                status="recovered",
                rollback_executed=True,
                rollback_verified=True,
            )
        )
        # Endpoint A is still unresolved BOTH directly AND globally!
        unres_a = ep_archive.latest_unresolved_rollout_failure(ep_a)
        unres_global = ep_archive.latest_unresolved_rollout_failure("")
        assert unres_a is not None and unres_a["candidate_id"] == "g0001-a-fail"
        assert unres_global is not None and unres_global["candidate_id"] == "g0001-a-fail"
        assert ep_archive.latest_unresolved_rollout_failure(ep_b) is None

        # Only recovering endpoint A itself clears both A and global!
        ep_archive.record_self_host_rollout(
            SelfHostRolloutReceipt(
                candidate_id="recovery-a",
                branch_name="",
                target_commit_sha="aaaa1111",
                previous_commit_sha="aaaa1111",
                previous_api_base=ep_a,
                active_api_base=ep_a,
                active_commit_sha="aaaa1111",
                status="recovered",
                rollback_executed=True,
                rollback_verified=True,
            )
        )
        assert ep_archive.latest_unresolved_rollout_failure(ep_a) is None
        assert ep_archive.latest_unresolved_rollout_failure("") is None

        # Codex incremental review P1: same endpoint `rollback_failed -> recovered -> rollback_failed`
        # Old recovery MUST NOT clear a newer failure; reopening SQLite must remain halted!
        ep_archive.record_self_host_rollout(
            SelfHostRolloutReceipt(
                candidate_id="g0002-a-fail-again",
                branch_name="evolith/accepted-g0002-a-fail-again",
                target_commit_sha="eeee5555",
                previous_commit_sha="aaaa1111",
                previous_api_base=ep_a,
                candidate_api_base="http://127.0.0.1:8082/v1",
                status="rollback_failed",
                rollback_executed=True,
                rollback_verified=False,
                reasons=("second rollback failure on endpoint A",),
            )
        )

    reopened_ep_repo = tmp_path / "ep-repo"
    ep_sha = _init_mini_repo(reopened_ep_repo)
    with XEngineArchive(tmp_path / "multi-ep.sqlite3") as reopened_ep_archive:
        unres_a2 = reopened_ep_archive.latest_unresolved_rollout_failure(ep_a)
        unres_global2 = reopened_ep_archive.latest_unresolved_rollout_failure("")
        assert unres_a2 is not None and unres_a2["candidate_id"] == "g0002-a-fail-again"
        assert unres_global2 is not None and unres_global2["candidate_id"] == "g0002-a-fail-again"

        ep_driver = _FakeRolloutDriver(incumbent_sha=ep_sha, incumbent_base=ep_a)
        ep_proposer = _SelfHostingStepProposer(
            "worker/xengine_worker/models/deepseek_v41_sm120.py", ep_driver
        )
        ep_task = XEngineRSITask(
            project_root=tmp_path,
            source_repo=reopened_ep_repo,
            state_dir_override=tmp_path / "ep-state",
            baseline_sha=ep_sha,
            allowed_roots=("worker/xengine_worker/models/deepseek_v41_sm120.py",),
            screen_tiers="in512_c16",
            verify_tiers="in512_c128",
            max_generations=2,
            proposer_backend="xengine",
            proposer_api_base=ep_a,
            enable_self_host_rollout=True,
            enable_tree_search=False,
        )
        with pytest.raises(SelfHostRolloutHaltedError, match="Evolith-Rollout-Halt"):
            XEngineRSILoop(
                ep_task,
                archive=reopened_ep_archive,
                proposer=ep_proposer,
                remote=_AcceptingRemote(),
                self_host_driver=ep_driver,
            ).run()
        assert len(ep_proposer.called_endpoints) == 0

    # 11. Codex PR #209 review: a failed candidate_api_base in another endpoint's rolled_back
    # receipt MUST NOT clear an unresolved rollback_failed halt on that endpoint!
    # Repro:
    #   (1) A -> C: post-switch probe fails & rollback raises => rollback_failed (active="")
    #   (2) B -> A: post-switch probe fails & rolls back to B => rolled_back (active=B)
    # After closing & reopening SQLite after each write, A and global MUST still stay halted!
    cand_ep_db = tmp_path / "cand-ep-not-resolved.sqlite3"
    ep_a2 = "http://127.0.0.1:8180/v1"
    ep_b2 = "http://127.0.0.1:8280/v1"
    ep_c2 = "http://127.0.0.1:8380/v1"
    drv_a_fail = _FakeRolloutDriver(
        incumbent_sha="aaaa1111",
        incumbent_base=ep_a2,
        candidate_base=ep_c2,
        post_switch_fail=True,
        rollback_raises=RuntimeError("rollback boom on A"),
    )
    rec_a_fail = execute_controlled_self_host_rollout(
        candidate_id="g0001-a-to-c-fail",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-a-to-c-fail",
        target_commit_sha="cccc3333",
        driver=drv_a_fail,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert rec_a_fail.status == "rollback_failed"
    assert rec_a_fail.previous_api_base == ep_a2
    assert rec_a_fail.candidate_api_base == ep_c2
    assert rec_a_fail.active_api_base == ""
    with XEngineArchive(cand_ep_db) as arch1:
        arch1.record_self_host_rollout(rec_a_fail)

    with XEngineArchive(cand_ep_db) as arch1_check:
        r_a = arch1_check.latest_unresolved_rollout_failure(ep_a2)
        r_g = arch1_check.latest_unresolved_rollout_failure("")
        assert r_a is not None and r_a["candidate_id"] == "g0001-a-to-c-fail"
        assert r_g is not None and r_g["candidate_id"] == "g0001-a-to-c-fail"

    drv_b_rb = _FakeRolloutDriver(
        incumbent_sha="bbbb2222",
        incumbent_base=ep_b2,
        candidate_base=ep_a2,
        post_switch_fail=True,
    )
    rec_b_rb = execute_controlled_self_host_rollout(
        candidate_id="g0002-b-to-a-rb",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0002-b-to-a-rb",
        target_commit_sha="dddd4444",
        driver=drv_b_rb,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert rec_b_rb.status == "rolled_back"
    assert rec_b_rb.rollback_verified is True
    assert rec_b_rb.previous_api_base == ep_b2
    assert rec_b_rb.candidate_api_base == ep_a2
    assert rec_b_rb.active_api_base == ep_b2
    with XEngineArchive(cand_ep_db) as arch2:
        arch2.record_self_host_rollout(rec_b_rb)

    with XEngineArchive(cand_ep_db) as arch2_check:
        still_a = arch2_check.latest_unresolved_rollout_failure(ep_a2)
        still_global = arch2_check.latest_unresolved_rollout_failure("")
        assert still_a is not None and still_a["candidate_id"] == "g0001-a-to-c-fail"
        assert still_global is not None and still_global["candidate_id"] == "g0001-a-to-c-fail"
        assert arch2_check.latest_unresolved_rollout_failure(ep_b2) is None

    # 12. Codex review #4: SHA-512 OCI image-digest-only rollout (XEngine#130)!
    dig_a = "sha512:" + "a1" * 64
    dig_b = "sha512:" + "b2" * 64
    dig_driver = _FakeRolloutDriver(incumbent_sha=dig_a)
    res_dig = execute_controlled_self_host_rollout(
        candidate_id="g0001-sha512",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-sha512",
        target_commit_sha=dig_b,
        driver=dig_driver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert res_dig.status == "rolled_out"
    assert res_dig.active_commit_sha == dig_b
    assert res_dig.post_switch_parity_rate == 1.0


def test_p0_2_http_canary_command_driver_e2e(tmp_path: Path) -> None:
    deploy_sh = tmp_path / "deploy.sh"
    switch_sh = tmp_path / "switch.sh"
    rollback_sh = tmp_path / "rollback.sh"
    deploy_sh.write_text("#!/usr/bin/env bash\necho http://127.0.0.1:8091/v1\n", encoding="utf-8")
    switch_sh.write_text("#!/usr/bin/env bash\necho http://127.0.0.1:8091/v1\n", encoding="utf-8")
    rollback_sh.write_text("#!/usr/bin/env bash\necho rolled_back\n", encoding="utf-8")
    for p in (deploy_sh, switch_sh, rollback_sh):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    def handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        sha = "aaaa1111" if port == 8090 else "cccc3333"
        inst = "xe-rep-a" if port == 8090 else "xe-rep-b"
        if request.url.path == "/version":
            return httpx.Response(
                200,
                json={"engine": "xengine", "commit_sha": sha, "instance_id": inst},
            )
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][0]["content"]
        reply = "42" if "17 + 25" in prompt else "EVOLITH_CANARY_OK"
        return httpx.Response(
            200,
            headers={
                "X-Evolith-Engine": "xengine",
                "X-XEngine-Commit": sha,
                "X-XEngine-Instance-Id": inst,
            },
            json={
                "choices": [{"message": {"content": reply}}],
                "usage": {"completion_tokens": 16},
                "timings": {"decode_tok_s": 130.0 if port == 8090 else 175.0, "ttft_ms": 12.0},
            },
        )

    driver = HttpCanaryCommandDriver(
        production_api_base="http://127.0.0.1:8090/v1",
        model="DeepSeek-V4.1-Flash",
        deploy_cmd=[str(deploy_sh)],
        switch_cmd=[str(switch_sh)],
        rollback_cmd=[str(rollback_sh)],
        transport=httpx.MockTransport(handler),
    )
    custom = tmp_path / "custom-archive" / "accepted-xengine.git"
    bound = driver.for_candidate_repo(custom)
    assert bound.candidate_repo == custom.resolve()
    assert driver.candidate_repo is None
    with pytest.raises(ValueError, match="differs from the accepted repository"):
        bound.for_candidate_repo(tmp_path / "another.git")
    receipt = execute_controlled_self_host_rollout(
        candidate_id="g0001-http",
        candidate_status=CandidateStatus.ACCEPTED,
        branch_name="evolith/accepted-g0001-http",
        target_commit_sha="cccc3333",
        driver=driver,
        config=SelfHostRolloutConfig(enabled=True),
    )
    assert receipt.status == "rolled_out"
    assert receipt.active_api_base == "http://127.0.0.1:8091/v1"
    assert receipt.active_commit_sha == "cccc3333"
    assert receipt.post_switch_parity_rate == 1.0


class _SelfHostingStepProposer:
    """Proposer stub emitting attested XEngine telemetry and tracking invoked endpoints."""

    def __init__(self, rel_path: str, driver: _FakeRolloutDriver) -> None:
        self.rel_path = rel_path
        self.driver = driver
        self.api_base = driver.active_base
        self.called_endpoints: list[tuple[str, str]] = []
        self.last_attestation: ProposerSessionAttestation | None = None
        self._step = 0

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self._step += 1
        target = candidate_dir / self.rel_path
        target.write_text(f"STEP_TUNE = {self._step + 1}\n", encoding="utf-8")
        tok_s = 120.0 if self.api_base == self.driver.incumbent_base else 180.0
        wall_s = 2.0 if self.api_base == self.driver.incumbent_base else 1.2
        sha = self.driver.active_sha
        inst = "xe-gen0-01" if self.api_base == self.driver.incumbent_base else "xe-gen1-01"
        self.called_endpoints.append((self.api_base, sha))
        self.last_attestation = ProposerSessionAttestation(
            proposer_backend="xengine",
            api_base=self.api_base,
            serving_engine="xengine",
            engine_commit_sha=sha,
            engine_instance_id=inst,
            endpoint_verified=True,
            completion_tokens=int(tok_s * wall_s),
            propose_wall_s=wall_s,
            decode_tok_s=tok_s,
            ttft_ms=22.0 if tok_s == 120.0 else 14.0,
        )
        return (
            f'EVOLITH_PROPOSAL_JSON: {{"hypothesis": "Step {self._step}", '
            f'"niche_key": "(plane=l2_scheduler,focus=step_{self._step})", '
            f'"patch_summary": "STEP_TUNE={self._step + 1}"}}\n'
        )


class _AcceptingRemote:
    @staticmethod
    def _write_bench(path: Path, tps: float, label: str = "in512_c16", repeats: int = 1) -> Path:
        rows = [
            {
                "label": label,
                "repeat": rep,
                "output_throughput_tok_s": tps,
                "median_ttft_ms": 12.0,
                "p99_itl_ms": 8.0,
                "mean_tpot_ms": 6.0,
                "idle_kv_cache_usage": 0.0,
            }
            for rep in range(repeats)
        ]
        path.write_text(json.dumps({"tiers": rows}), encoding="utf-8")
        return path

    @staticmethod
    def _write_parity(path: Path) -> Path:
        path.write_text(
            json.dumps(
                {
                    "triton_recompilations": 0,
                    "kv_pages_before": 100,
                    "kv_pages_after": 100,
                    "cases": [
                        {
                            "name": "prime_squares_table",
                            "single_match": {"exact_token_match_rate": 1.0},
                            "batched_match": {"exact_token_match_rate": 1.0},
                            "chunked_match": {"exact_token_match_rate": 1.0},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    def preflight(self) -> None:
        return None

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        p = baseline_archive.parent / f"{baseline_hash[:8]}-base-screen.json"
        return self._write_bench(p, 1000.0, label="in512_c16", repeats=1)

    def screen(self, candidate_id: str, candidate_archive: Path, evidence_dir: Path) -> Path:
        self._write_parity(evidence_dir / "screen-parity.json")
        return self._write_bench(
            evidence_dir / "screen-metrics.json", 1150.0, label="in512_c16", repeats=1
        )

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence_dir: Path,
    ) -> tuple[Path, Path, Path]:
        base = self._write_bench(
            evidence_dir / "baseline-metrics.json", 1000.0, label="in512_c128", repeats=4
        )
        cand = self._write_bench(
            evidence_dir / "candidate-metrics.json", 1150.0, label="in512_c128", repeats=4
        )
        parity = self._write_parity(evidence_dir / "verify-parity.json")
        return cand, base, parity


def test_p0_loop_halts_immediately_after_rollback_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #208 P0: When rollback fails, persist receipt and STOP before issuing Gen 2 proposals."""
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    sha = _init_mini_repo(repo)
    rel = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    state_dir = tmp_path / "state"

    driver = _FakeRolloutDriver(
        incumbent_sha=sha,
        post_switch_fail=True,
        rollback_raises=RuntimeError("rollback crashed"),
    )
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir_override=state_dir,
        baseline_sha=sha,
        allowed_roots=(rel,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=3,
        proposer_backend="xengine",
        proposer_api_base=driver.incumbent_base,
        auto_sync_accepted_branches=True,
        enable_self_host_rollout=True,
        enable_tree_search=False,
    )
    proposer = _SelfHostingStepProposer(rel, driver)
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(
            task,
            archive=archive,
            proposer=proposer,
            remote=_AcceptingRemote(),
            self_host_driver=driver,
        )
        statuses = loop.run()

        # Stopped after Gen 1: Gen 2 and Gen 3 MUST NOT propose against unknown-state endpoint!
        assert len(statuses) == 1
        assert statuses == [CandidateStatus.ACCEPTED]
        assert len(proposer.called_endpoints) == 1
        rollouts = archive.list_self_host_rollouts()
        assert len(rollouts) == 1
        assert rollouts[0]["status"] == "rollback_failed"
        assert rollouts[0]["active_commit_sha"] == ""
        assert rollouts[0]["active_api_base"] == ""
        summary = build_rsi_flywheel_summary(archive)
        assert summary.rollback_failed_count == 1
        receipt_files = list((task.state_dir / "evidence").rglob("self-host-rollout-receipt.json"))
        assert len(receipt_files) == 1
        assert json.loads(receipt_files[0].read_text(encoding="utf-8"))["status"] == "rollback_failed"

    # Codex review #1: Close & reopen SQLite, create brand-new XEngineRSILoop -> MUST remain halted!
    db_path = task.state_dir / "archive.sqlite3"
    with XEngineArchive(db_path) as reopened_archive:
        fresh_loop = XEngineRSILoop(
            task,
            archive=reopened_archive,
            proposer=proposer,
            remote=_AcceptingRemote(),
            self_host_driver=driver,
        )
        with pytest.raises(SelfHostRolloutHaltedError, match="Evolith-Rollout-Halt"):
            fresh_loop.run()
        # Zero new proposals were issued!
        assert len(proposer.called_endpoints) == 1

        # resume() must also be blocked while rollback_failed is unresolved!
        first_cid = reopened_archive.list_candidates()[0]["candidate_id"]
        with pytest.raises(SelfHostRolloutHaltedError, match="Evolith-Rollout-Halt"):
            fresh_loop.resume(str(first_cid))

        # Unverified recovery attempt (driver still on B) MUST stay halted!
        failed_rec = verify_and_record_rollout_recovery(
            driver=driver,
            expected_commit_sha=sha,
            expected_api_base=driver.incumbent_base,
            expected_outputs=("42", "EVOLITH_CANARY_OK"),
        )
        assert failed_rec.status == "rollback_failed"
        reopened_archive.record_self_host_rollout(failed_rec)
        with pytest.raises(SelfHostRolloutHaltedError, match="Evolith-Rollout-Halt"):
            XEngineRSILoop(
                task,
                archive=reopened_archive,
                proposer=proposer,
                remote=_AcceptingRemote(),
                self_host_driver=driver,
            ).run()
        assert len(proposer.called_endpoints) == 1

        # Now restore endpoint to incumbent SHA + exact outputs, verify recovery, and append receipt!
        driver.rollback_raises = None
        driver.post_switch_fail = False
        driver.active_sha = sha
        driver.active_base = driver.incumbent_base
        driver.switched = False
        ok_rec = verify_and_record_rollout_recovery(
            driver=driver,
            expected_commit_sha=sha,
            expected_api_base=driver.incumbent_base,
            expected_outputs=("42", "EVOLITH_CANARY_OK"),
        )
        assert ok_rec.status == "recovered"
        assert ok_rec.rollback_verified is True
        assert ok_rec.rollback_parity_rate == 1.0
        reopened_archive.record_self_host_rollout(ok_rec)

    # Reopen SQLite again after verified recovery -> evolution is unblocked!
    with XEngineArchive(db_path) as recovered_archive:
        recovered_task = task.model_copy(update={"max_generations": 1})
        recovered_loop = XEngineRSILoop(
            recovered_task,
            archive=recovered_archive,
            proposer=proposer,
            remote=_AcceptingRemote(),
            self_host_driver=driver,
        )
        rec_statuses = recovered_loop.run()
        assert rec_statuses == [CandidateStatus.ACCEPTED]
        assert len(proposer.called_endpoints) == 2


def test_p0_p1_closed_loop_rollout_upgrades_serving_engine_for_next_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *_a, **_kw: None)
    repo = tmp_path / "xengine"
    sha = _init_mini_repo(repo)
    rel = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    state_dir = tmp_path / "state"

    driver = _FakeRolloutDriver(incumbent_sha=sha)
    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir_override=state_dir,
        baseline_sha=sha,
        allowed_roots=(rel,),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=2,
        proposer_backend="xengine",
        proposer_api_base=driver.incumbent_base,
        auto_sync_accepted_branches=True,
        enable_self_host_rollout=True,
        enable_tree_search=False,
    )
    proposer = _SelfHostingStepProposer(rel, driver)
    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        loop = XEngineRSILoop(
            task,
            archive=archive,
            proposer=proposer,
            remote=_AcceptingRemote(),
            self_host_driver=driver,
        )
        statuses = loop.run()

        assert statuses == [CandidateStatus.ACCEPTED, CandidateStatus.ACCEPTED]
        assert len(proposer.called_endpoints) == 2
        assert proposer.called_endpoints[0] == (driver.incumbent_base, sha)
        assert proposer.called_endpoints[1][0] == driver.candidate_base
        assert proposer.called_endpoints[1][1] != sha

        rollouts = archive.list_self_host_rollouts()
        assert len(rollouts) == 2
        assert rollouts[0]["status"] == "rolled_out"

        flywheel = json.loads(
            (task.state_dir / "self-hosting-flywheel.json").read_text(encoding="utf-8")
        )
        assert (task.state_dir / "rsi-flywheel-metrics.json").is_file()
        assert flywheel["total_sessions"] == 2
        assert flywheel["self_hosted_sessions"] == 2
        assert flywheel["self_hosted_ratio"] == 1.0
        assert flywheel["meets_target"] is True
        assert len(flywheel["attested_engine_versions"]) == 2

        rsi_summary = build_rsi_flywheel_summary(archive)
        assert rsi_summary.verified_self_hosted_epochs == 2
        assert rsi_summary.successful_rollout_count >= 1
        assert rsi_summary.decode_tok_s_acceleration_ratio == 1.5
        assert all(ep.accept_rate == 1.0 for ep in rsi_summary.epochs)
        assert all(ep.experiments_per_hour is not None for ep in rsi_summary.epochs)

        roi = build_harness_roi_report(archive)
        assert roi.rsi_flywheel is not None
        assert roi.rsi_flywheel.decode_tok_s_acceleration_ratio == 1.5


# ---------------------------------------------------------------------------
# P1-4: Append-only proposer_sessions (Scout, Advisor, Builder, D&C, Failed, Auto-Compose, Legacy)
# ---------------------------------------------------------------------------


def test_p1_proposer_sessions_records_scout_advisor_builder_workers_failed_and_excludes_auto_compose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *_a, **_kw: None)

    repo = tmp_path / "xengine"
    sha = _init_mini_repo(repo)
    rel_a = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    rel_b = "worker/xengine_worker/runtime_loop.py"
    state_dir = tmp_path / "state"

    verified_att = ProposerSessionAttestation(
        proposer_backend="xengine",
        api_base="http://127.0.0.1:8080/v1",
        serving_engine="xengine",
        engine_commit_sha="aabbccdd",
        engine_instance_id="xe-rep-01",
        endpoint_verified=True,
        propose_wall_s=0.5,
        decode_tok_s=140.0,
    )
    external_adv_att = ProposerSessionAttestation(
        proposer_backend="gemini",
        api_base="https://generativelanguage.googleapis.com/v1beta",
        serving_engine="external_gemini",
        endpoint_verified=False,
        propose_wall_s=0.8,
    )

    class _RoleTrackingProposer:
        def __init__(self) -> None:
            self.last_attestation: ProposerSessionAttestation | None = None
            self.calls = 0

        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            self.calls += 1
            self.last_attestation = verified_att
            if "Optional Stage-1 Scout Probe Protocol" in prompt:
                return "EVOLITH_SCOUT_PROBE_BEGIN\nprint('ok')\nEVOLITH_SCOUT_PROBE_END\n"
            if self.calls == 2:
                # Simulate a failed builder call -> must still be appended as outcome="failed"!
                raise RuntimeError("transient proposer parse error")
            (candidate_dir / rel_a).write_text("STEP_TUNE = 9\n", encoding="utf-8")
            return 'EVOLITH_PROPOSAL_JSON: {"hypothesis": "h", "niche_key": "n1", "patch_summary": "p"}\n'

    class _AdvisorStub:
        def __init__(self) -> None:
            self.last_attestation = external_adv_att

        def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
            return "Try a smaller change."

    class _ProbeRemote(_AcceptingRemote):
        def run_probe(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"status": "ok"}

    task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir_override=state_dir,
        baseline_sha=sha,
        allowed_roots=(rel_a, rel_b),
        screen_tiers="in512_c16",
        verify_tiers="in512_c128",
        max_generations=1,
        proposer_backend="xengine",
        proposer_api_base="http://127.0.0.1:8080/v1",
        enable_scout_probe=True,
        enable_tree_search=False,
        advisor_stall_trigger=2,
    )

    with XEngineArchive(task.state_dir / "archive.sqlite3") as archive:
        # 1. Seed 2 historical legacy unknown candidates (no proposer_sessions rows) to trigger advisor & test legacy denominator.
        for idx in (1, 2):
            archive.start_candidate(
                f"g000{idx}-legacy",
                idx,
                None,
                b"diff --git a/a b/a\n",
                f"h_legacy_{idx}",
                upstream_sha=sha,
                proposer_backend="openai",
            )
            archive.finish_candidate(
                f"g000{idx}-legacy", CandidateStatus.VERIFY_REJECTED, "", "old fail"
            )

        # Run 1 generation: Scout (ok) + Advisor (ok) + Builder (failed)!
        loop = XEngineRSILoop(
            task,
            archive=archive,
            proposer=_RoleTrackingProposer(),
            advisor_proposer=_AdvisorStub(),
            remote=_ProbeRemote(),
        )
        statuses = loop.run()
        assert statuses == [CandidateStatus.LOCAL_REJECTED]

        sessions = archive.list_proposer_sessions()
        assert [(s["role"], s["outcome"]) for s in sessions] == [
            ("scout", "succeeded"),
            ("advisor", "succeeded"),
            ("builder", "failed"),
        ]

        # 2. Verify Divide-and-Conquer parallel workers + fixer append sessions!
        dc_task = task.model_copy(
            update={
                "enable_scout_probe": False,
                "divide_and_conquer": True,
                "fanout": 2,
                "fanout_max_fix_attempts": 1,
                "max_generations": 1,
            }
        )
        phase_map = StepPhaseMap(
            source="kineto",
            total_step_ms=10.0,
            phases=(
                PhaseSlice(
                    phase_id="moe_gemm",
                    duration_ms=5.0,
                    cost_share=0.5,
                    suggested_roots=(rel_a,),
                    niche_key="(plane=l1_kernel,focus=moe)",
                ),
                PhaseSlice(
                    phase_id="launch_gap",
                    duration_ms=5.0,
                    cost_share=0.5,
                    suggested_roots=(rel_b,),
                    niche_key="(plane=l2_scheduler,focus=loop)",
                ),
            ),
        )
        monkeypatch.setattr("evolith.xengine.loop.build_step_phase_map", lambda *_a, **_kw: phase_map)

        worker_attempts: dict[str, int] = {}

        def _worker_factory(wtask: XEngineRSITask) -> Any:
            target_rel = wtask.allowed_roots[0]

            class _WProp:
                def __init__(self) -> None:
                    self.task = wtask
                    self.last_attestation = verified_att

                def propose(self, cdir: Path, prompt: str, evdir: Path) -> str:
                    cnt = worker_attempts.get(target_rel, 0) + 1
                    worker_attempts[target_rel] = cnt
                    if target_rel == rel_a and cnt == 1:
                        # Trigger 1 fixer retry!
                        raise RuntimeError("diff failed git apply")
                    (cdir / target_rel).write_text(f"UPDATED_{cnt} = 2\n", encoding="utf-8")
                    return f'EVOLITH_PROPOSAL_JSON: {{"hypothesis": "opt {target_rel}", "niche_key": "n_{target_rel}", "patch_summary": "upd"}}\n'

            return _WProp()

        dc_loop = XEngineRSILoop(
            dc_task,
            archive=archive,
            proposer=_RoleTrackingProposer(),
            proposer_factory=_worker_factory,
            remote=_AcceptingRemote(),
        )
        dc_statuses = dc_loop.run()
        assert dc_statuses == [CandidateStatus.ACCEPTED]

        roles_after_dc = [(s["role"], s["outcome"]) for s in archive.list_proposer_sessions()]
        assert ("worker", "failed") in roles_after_dc
        assert ("fixer", "succeeded") in roles_after_dc
        assert ("worker", "succeeded") in roles_after_dc
        session_count_before_compose = len(archive.list_proposer_sessions())

        # 3. Verify zero-call AUTO_COMPOSE does NOT inherit prior attestation or inflate denominator!
        composed_diff = (
            f"diff --git a/{rel_b} b/{rel_b}\n"
            f"--- a/{rel_b}\n"
            f"+++ b/{rel_b}\n"
            "@@ -1 +1 @@\n"
            "-UPDATED_1 = 2\n"
            "+UPDATED_1 = 3\n"
        ).encode("utf-8")

        compose_target = AutoComposeTarget(
            composition_key="pair_ab",
            left_id="g0001-legacy",
            right_id="g0002-legacy",
            left_gain=0.02,
            right_gain=0.02,
            additive_gain_estimate=0.04,
            combined_loc=2,
            changed_files=(rel_b,),
            hypothesis="Zero-call orthogonal compose",
            composed_patch=composed_diff,
        )

        ac_task = task.model_copy(
            update={"enable_scout_probe": False, "enable_tree_search": True, "max_generations": 1}
        )
        ac_loop = XEngineRSILoop(
            ac_task,
            archive=archive,
            proposer=_RoleTrackingProposer(),
            remote=_AcceptingRemote(),
        )
        # Seed _last_proposer_attestation to prove AUTO_COMPOSE clears and never inherits it!
        ac_loop._last_proposer_attestation = verified_att
        monkeypatch.setattr(
            ac_loop,
            "_select_branch_and_campaign",
            lambda **_kw: (
                TreeBranchPlan(
                    kind=TreeBranchKind.AUTO_COMPOSE,
                    rationale="test zero-call compose",
                    compose_target=compose_target,
                ),
                None,
                None,
                None,
                False,
            ),
        )
        ac_statuses = ac_loop.run()
        assert ac_statuses == [CandidateStatus.ACCEPTED]
        # Zero new proposer_sessions rows added by AUTO_COMPOSE!
        assert len(archive.list_proposer_sessions()) == session_count_before_compose

        # Check legacy accounting & denominator:
        # 6 actual sessions (scout, advisor, builder-fail, worker-fail, fixer-ok, worker-ok)
        # + 2 legacy unknown candidates = 8 total (AUTO_COMPOSE excluded!).
        all_atts = archive.list_proposer_attestations(include_legacy_unknown=True)
        only_recorded = archive.list_proposer_attestations(include_legacy_unknown=False)
        assert len(only_recorded) == session_count_before_compose
        assert len(all_atts) == session_count_before_compose + 2

        fw = evaluate_self_hosting_flywheel(all_atts)
        assert fw.total_sessions == session_count_before_compose + 2
        assert fw.legacy_unknown_sessions == 2
        assert fw.failed_sessions == 2
        assert fw.self_hosted_sessions == session_count_before_compose - 1  # all except gemini advisor


# ---------------------------------------------------------------------------
# P1-5: CLI explicit authorization, missing-driver rejection, and CLI -> Gen 2 path
# ---------------------------------------------------------------------------


def test_p1_cli_rollout_default_disabled_rejects_missing_driver_and_runs_next_gen_on_new_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "XEngine"
    sha = _init_mini_repo(repo)
    rel = "worker/xengine_worker/models/deepseek_v41_sm120.py"
    runner = CliRunner()

    # 1. Programmatic guard: enable_self_host_rollout=True without driver fails closed!
    bad_task = XEngineRSITask(
        project_root=tmp_path,
        source_repo=repo,
        state_dir_override=tmp_path / "st-bad",
        baseline_sha=sha,
        allowed_roots=(rel,),
        enable_self_host_rollout=True,
    )
    with XEngineArchive(tmp_path / "st-bad" / "archive.sqlite3") as archive:
        with pytest.raises(ValueError, match="Evolith-Rollout-00"):
            XEngineRSILoop(bad_task, archive=archive, self_host_driver=None)

    # 2. CLI: --enable-self-host-rollout without driver hooks -> explicit error!
    monkeypatch.chdir(tmp_path)
    missing_res = runner.invoke(
        app,
        [
            "xengine-evolve",
            "--source",
            str(repo),
            "--baseline-sha",
            sha,
            "--propose-only",
            "--proposer",
            "xengine",
            "--proposer-api-base",
            "http://127.0.0.1:8080/v1",
            "--enable-self-host-rollout",
        ],
    )
    assert missing_res.exit_code != 0
    assert "Evolith-Rollout-CLI-01" in missing_res.output

    # 3. CLI: --enable-self-host-rollout with external API base -> explicit error!
    ext_res = runner.invoke(
        app,
        [
            "xengine-evolve",
            "--source",
            str(repo),
            "--baseline-sha",
            sha,
            "--propose-only",
            "--proposer",
            "openai",
            "--proposer-api-base",
            "https://api.openai.com/v1",
            "--enable-self-host-rollout",
            "--self-host-deploy-cmd",
            "echo deploy",
            "--self-host-switch-cmd",
            "echo switch",
            "--self-host-rollback-cmd",
            "echo rb",
        ],
    )
    assert ext_res.exit_code != 0
    assert "Evolith-Rollout-CLI-02" in ext_res.output

    # 4. Full CLI -> build_self_host_driver_from_cli -> XEngineRSILoop -> Gen 2 hits upgraded endpoint!
    deploy_sh = tmp_path / "deploy.sh"
    switch_sh = tmp_path / "switch.sh"
    rollback_sh = tmp_path / "rollback.sh"
    active_sha_file = tmp_path / "active_cand_sha.txt"
    deploy_sh.write_text(
        "#!/usr/bin/env bash\nset -eu\n"
        'test "$(git -C "$EVOLITH_ROLLOUT_REPO" rev-parse "$EVOLITH_ROLLOUT_BRANCH")" '
        ' = "$EVOLITH_ROLLOUT_COMMIT_SHA"\n'
        f"echo \"$EVOLITH_ROLLOUT_COMMIT_SHA\" > {active_sha_file}\n"
        "echo http://127.0.0.1:8191/v1\n",
        encoding="utf-8",
    )
    switch_sh.write_text(
        "#!/usr/bin/env bash\necho \"$EVOLITH_ROLLOUT_TARGET_API_BASE\"\n",
        encoding="utf-8",
    )
    rollback_sh.write_text("#!/usr/bin/env bash\necho rolled_back\n", encoding="utf-8")
    for p in (deploy_sh, switch_sh, rollback_sh):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    proposer_urls: list[str] = []
    step_counter = {"n": 0}

    def mock_http(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        if port == 8190:
            cur_sha, inst, tok_s = sha, "xe-cli-gen0", 120.0
        else:
            cur_sha = active_sha_file.read_text(encoding="utf-8").strip() if active_sha_file.is_file() else sha
            inst, tok_s = "xe-cli-gen1", 175.0
        if request.url.path == "/version":
            return httpx.Response(
                200,
                json={"engine": "xengine", "commit_sha": cur_sha, "instance_id": inst},
            )
        body = json.loads(request.content.decode("utf-8"))
        user_msg = body["messages"][-1]["content"]
        if "17 + 25" in user_msg:
            content = "42"
        elif "EVOLITH_CANARY_OK" in user_msg:
            content = "EVOLITH_CANARY_OK"
        else:
            proposer_urls.append(str(request.url))
            step_counter["n"] += 1
            cur_v = step_counter["n"]
            content = (
                f"FILE: {rel}\n"
                "<<<<<<< SEARCH\n"
                f"STEP_TUNE = {cur_v}\n"
                "=======\n"
                f"STEP_TUNE = {cur_v + 1}\n"
                ">>>>>>> REPLACE\n"
                f'EVOLITH_PROPOSAL_JSON: {{"hypothesis": "cli step {cur_v}", '
                f'"niche_key": "(plane=l2_scheduler,focus=cli_{cur_v})", '
                f'"patch_summary": "STEP_TUNE={cur_v + 1}"}}\n'
            )
        return httpx.Response(
            200,
            headers={
                "X-Evolith-Engine": "xengine",
                "X-XEngine-Commit": cur_sha,
                "X-XEngine-Instance-Id": inst,
            },
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"completion_tokens": 32},
                "timings": {"decode_tok_s": tok_s, "ttft_ms": 10.0},
            },
        )

    transport = httpx.MockTransport(mock_http)
    orig_driver_init = HttpCanaryCommandDriver.__init__

    def _patched_driver_init(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = transport
        orig_driver_init(self, *args, **kwargs)

    orig_prop_init = OpenAICompatibleProposer.__init__

    def _patched_prop_init(self: Any, *args: Any, **kwargs: Any) -> None:
        kwargs["transport"] = transport
        kwargs["probe_engine_metadata"] = False
        orig_prop_init(self, *args, **kwargs)

    orig_loop_init = XEngineRSILoop.__init__

    def _patched_loop_init(self: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("remote") is None:
            kwargs["remote"] = _AcceptingRemote()
        orig_loop_init(self, *args, **kwargs)

    monkeypatch.setattr(HttpCanaryCommandDriver, "__init__", _patched_driver_init)
    monkeypatch.setattr(OpenAICompatibleProposer, "__init__", _patched_prop_init)
    monkeypatch.setattr(XEngineRSILoop, "__init__", _patched_loop_init)
    monkeypatch.setattr("evolith.xengine.loop.run_local_gates", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_dispatch_verification", lambda *_a, **_kw: None)
    monkeypatch.setattr("evolith.xengine.loop.run_formal_verification", lambda *_a, **_kw: None)

    orig_build_task = __import__(
        "evolith.cli_xengine.evolution", fromlist=["build_xengine_task"]
    ).build_xengine_task

    def _narrow_task(*args: Any, **kwargs: Any) -> XEngineRSITask:
        t = orig_build_task(*args, **kwargs)
        return t.model_copy(
            update={
                "remote_host": "",
                "allowed_roots": (rel,),
                "screen_tiers": "in512_c16",
                "verify_tiers": "in512_c128",
                "auto_sync_accepted_branches": True,
            }
        )

    monkeypatch.setattr("evolith.cli_xengine.evolution.build_xengine_task", _narrow_task)

    ok_res = runner.invoke(
        app,
        [
            "xengine-evolve",
            "--source",
            str(repo),
            "--host",
            "dummy-host",
            "--baseline-sha",
            sha,
            "--campaign",
            "none",
            "--no-tree-search",
            "--generations",
            "2",
            "--proposer",
            "xengine",
            "--proposer-api-base",
            "http://127.0.0.1:8190/v1",
            "--enable-self-host-rollout",
            "--self-host-deploy-cmd",
            str(deploy_sh),
            "--self-host-switch-cmd",
            str(switch_sh),
            "--self-host-rollback-cmd",
            str(rollback_sh),
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output
    # Gen 1 used port 8190; after CLI-configured rollout, Gen 2 used port 8191!
    assert proposer_urls == [
        "http://127.0.0.1:8190/v1/chat/completions",
        "http://127.0.0.1:8191/v1/chat/completions",
    ]

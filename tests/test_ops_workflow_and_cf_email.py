"""Unit tests for Cloudflare Email notifications and GCP mobile ops workflow."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from evolith.core.knowledge import scan_privacy_leaks
from evolith.core.notify import (
    CloudflareEmailConfig,
    CloudflareEmailNotifier,
    EmailMessage,
    format_candidate_accepted_email,
    format_release_published_email,
)
from evolith.zstep.archive import ZStepArchive
from evolith.zstep.ops_workflow import (
    MobileStatusSnapshot,
    RepoStatusSummary,
    collect_mobile_status,
    render_mobile_status,
    run_promote_workflow,
    run_publish_workflow,
)
from evolith.zstep.task import CandidateStatus

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cloudflare_email_config_redacts_token_and_validates_fields() -> None:
    secret_val = "cf_live_super_secret_token_value_12345"
    cfg = CloudflareEmailConfig.from_env(
        {
            "CF_ACCOUNT_ID": "acct123456",
            "CF_EMAIL_API_TOKEN": secret_val,
            "CF_EMAIL_FROM": "ops@example.com",
            "EVOLITH_NOTIFY_EMAIL": "dest@example.com",
        }
    )
    assert cfg.send_url == "https://api.cloudflare.com/client/v4/accounts/acct123456/email/sending/send"
    assert secret_val not in repr(cfg)
    assert secret_val not in str(cfg)
    assert secret_val not in cfg.model_dump_json()

    with pytest.raises(ValueError, match="Missing required Cloudflare Email"):
        CloudflareEmailConfig.from_env({"CF_ACCOUNT_ID": "acct123456"})

    with pytest.raises(ValueError, match="Invalid email address"):
        CloudflareEmailConfig.from_env(
            {
                "CF_ACCOUNT_ID": "acct123456",
                "CF_EMAIL_API_TOKEN": "tok",
                "CF_EMAIL_FROM": "not-an-email",
                "EVOLITH_NOTIFY_EMAIL": "dest@example.com",
            }
        )


def test_cloudflare_email_notifier_sends_official_rest_payload_and_handles_errors() -> None:
    captured: dict[str, object] = {}
    mode = {"status": 200, "body": {"success": True, "result": {"id": "msg-001"}}}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            captured["path"] = self.path
            captured["auth"] = self.headers.get("Authorization")
            captured["content_type"] = self.headers.get("Content-Type")
            captured["payload"] = json.loads(raw)
            body = json.dumps(mode["body"]).encode("utf-8")
            self.send_response(int(mode["status"]))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}/client/v4"
        cfg = CloudflareEmailConfig.from_env(
            {
                "CF_ACCOUNT_ID": "acc_99",
                "CF_EMAIL_API_TOKEN": "tok_abc",
                "CF_EMAIL_FROM": "ops@example.com",
                "EVOLITH_NOTIFY_EMAIL": "phone@example.com",
                "CF_API_BASE_URL": base_url,
            }
        )
        notifier = CloudflareEmailNotifier(cfg)

        # Dry-run sends no HTTP request.
        dry = notifier.send(EmailMessage(subject="Dry", text="body"), dry_run=True)
        assert dry.dry_run is True
        assert dry.delivered is False
        assert "path" not in captured

        # Live POST verifies official endpoint, Bearer auth, and JSON payload.
        msg = format_candidate_accepted_email(
            candidate_id="cand-007",
            speedup=1.24,
            output_tps=1948.9,
            tpot_ms=12.23,
            ttft_ms=414.8,
            zstep_branch="evolith/accepted-cand-007",
            xengine_branch="evolith/accepted-cand-007",
            pr_urls=["https://github.com/EeroEternal/zstep/pull/999"],
        )
        receipt = notifier.send(msg)
        assert receipt.delivered is True
        assert receipt.http_status == 200
        assert captured["path"] == "/client/v4/accounts/acc_99/email/sending/send"
        assert captured["auth"] == "Bearer tok_abc"
        payload = captured["payload"]
        assert isinstance(payload, dict)
        assert payload["to"] == "phone@example.com"
        assert payload["from"] == "ops@example.com"
        assert "1948.90 tok/s" in payload["text"]
        assert "<html>" in payload["html"]

        # HTTP 401 failure returns structured non-delivered receipt without leaking token.
        mode["status"] = 401
        mode["body"] = {"success": False, "errors": [{"code": 10000, "message": "Auth error"}]}
        fail_receipt = notifier.send(
            format_release_published_email(
                engine="zstep",
                backend="sm120",
                tag="v1.6.2",
                image_ref="ghcr.io/example/zstep:v1.6.2-sm120",
                mirror_ref="",
                git_sha="abcdef1234567890",
                status="PUBLISHED",
            )
        )
        assert fail_receipt.delivered is False
        assert fail_receipt.http_status == 401
        assert "tok_abc" not in fail_receipt.model_dump_json()
    finally:
        server.shutdown()
        server.server_close()


def test_mobile_status_renderer_respects_phone_width_and_reads_archive(tmp_path: Path) -> None:
    db_path = tmp_path / "zstep_archive.db"
    arch = ZStepArchive(db_path)
    arch._conn.execute(
        """
        INSERT INTO candidates (candidate_id, generation, parent_id, patch, source_hash, status, geomean_gain)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ("cand-very-long-identifier-20261209-xyz", 1, None, b"diff --git", "abc", CandidateStatus.ACCEPTED.value, 0.145),
    )
    arch._conn.commit()

    snap = collect_mobile_status(
        evolith_repo=REPO_ROOT,
        zstep_repo=tmp_path / "missing_zstep",
        xengine_repo=None,
        archive_path=tmp_path,
        env={},
    )
    assert snap.total_candidates == 1
    assert snap.accepted_candidates == 1
    assert snap.email_configured is False

    rendered = render_mobile_status(snap, max_width=54)
    lines = rendered.splitlines()
    assert len(lines) >= 8
    assert all(len(line) <= 54 for line in lines)
    assert any("1/1 ACCEPTED" in line for line in lines)
    assert any("UNCONFIGURED" in line for line in lines)

    # Also test wide branch truncation stays <= 54 columns.
    wide_snap = MobileStatusSnapshot(
        generated_at_utc="2026-12-09 07:00Z",
        repos=[
            RepoStatusSummary(
                name="zstep",
                path="/opt/zstep",
                exists=True,
                branch="feat/super-extremely-long-branch-name-for-mobile-truncation-test",
                head_sha="1234567",
                dirty=True,
                worktree_count=3,
            )
        ],
        total_candidates=10,
        accepted_candidates=4,
        latest_accepted_id="cand-abcdefghijklmnopqrstuvwxyz",
        latest_accepted_gain=0.22,
        email_configured=True,
    )
    for line in render_mobile_status(wide_snap, max_width=50).splitlines():
        assert len(line) <= 50


def test_promote_and_publish_workflows_fail_closed_and_dispatch_email(tmp_path: Path) -> None:
    # 1. Promote rejects missing archive cleanly.
    res_missing = run_promote_workflow(
        archive_path=tmp_path / "nope.db",
        candidate_id="c1",
        zstep_repo=tmp_path,
        xengine_repo=tmp_path,
        evidence_dir=tmp_path / "ev",
        dry_run=True,
    )
    assert "not found" in res_missing.error

    # 2. Publish wrapper rejects `zstep` (public Docker images must target XEngine).
    bad_engine = run_publish_workflow(
        repo_root=tmp_path,
        engine="zstep",
        backend="sail-overlay",
        tag="v1.6.2",
        registry="ghcr.io/ex",
    )
    assert bad_engine.status == "FAILED"
    assert "Evolith-Publish-01" in bad_engine.error

    # 3. Publish wrapper runs XEngine publisher script and dispatches dry-run email.
    fake_repo = tmp_path / "xengine_fake"
    scripts_dir = fake_repo / "scripts"
    scripts_dir.mkdir(parents=True)
    pub_script = scripts_dir / "publish_release_image.py"
    pub_script.write_text(
        "import json\n"
        "print(json.dumps({'status': 'DRY_RUN_VALIDATED', 'plan': {"
        "'image_ref': 'ghcr.io/ex/xengine:v1.6.2-sail-overlay', "
        "'mirror_ref': '', 'git_sha': '1234567890abcdef'}}))\n",
        encoding="utf-8",
    )
    cfg = CloudflareEmailConfig.from_env(
        {
            "CF_ACCOUNT_ID": "acct1",
            "CF_EMAIL_API_TOKEN": "tok1",
            "CF_EMAIL_FROM": "ops@example.com",
            "EVOLITH_NOTIFY_EMAIL": "dest@example.com",
        }
    )
    pub_res = run_publish_workflow(
        repo_root=fake_repo,
        backend="sail-overlay",
        tag="v1.6.2",
        registry="ghcr.io/ex",
        push=False,
        notify=True,
        email_config=cfg,
        python_executable=sys.executable,
    )
    assert pub_res.engine == "xengine"
    assert pub_res.status == "DRY_RUN_VALIDATED"
    assert pub_res.image_ref == "ghcr.io/ex/xengine:v1.6.2-sail-overlay"
    assert pub_res.email_receipt is not None
    assert pub_res.email_receipt.dry_run is True


def test_gcp_deploy_templates_and_docs_are_privacy_clean() -> None:
    checked = [
        REPO_ROOT / "deploy" / "gcp" / "bootstrap_gcp_ops.sh",
        REPO_ROOT / "deploy" / "gcp" / "ops.env.example",
        REPO_ROOT / "deploy" / "gcp" / "systemd" / "evolith-nightly.service",
        REPO_ROOT / "deploy" / "gcp" / "systemd" / "evolith-nightly.timer",
        REPO_ROOT / "docs" / "gcp-mobile-ops-and-release-workflow.md",
    ]
    for path in checked:
        assert path.is_file(), f"Missing GCP ops artifact: {path}"
        content = path.read_text(encoding="utf-8")
        assert scan_privacy_leaks(content, path.name) == []
        assert "@qq.com" not in content.lower()
        assert "AIStack" not in content

    # Verify CLI exposes ops-* commands without import errors.
    proc = subprocess.run(
        [sys.executable, "-m", "evolith.cli", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for cmd_name in ("ops-status", "ops-notify-test", "ops-promote", "ops-publish"):
        assert cmd_name in proc.stdout

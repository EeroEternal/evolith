"""Cloudflare Email Service notification transport for Evolith operations.

Sends concise, mobile-readable plain-text and HTML email summaries via the official
Cloudflare Email Service REST API:
  POST https://api.cloudflare.com/client/v4/accounts/{account_id}/email/sending/send

All credentials and recipient addresses are loaded strictly from environment variables
or an external `chmod 600` env file on the orchestrator host (never committed to git).
"""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
import json
import os
from typing import Any
import urllib.error
import urllib.request

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class CloudflareEmailConfig(BaseModel):
    """Typed Cloudflare Email Service configuration with secret token redaction."""

    model_config = ConfigDict(extra="forbid")

    account_id: str = Field(min_length=1)
    api_token: SecretStr
    sender: str = Field(min_length=3)
    recipient: str = Field(min_length=3)
    endpoint_base: str = "https://api.cloudflare.com/client/v4"
    timeout_s: float = Field(default=15.0, gt=0.0, le=120.0)

    @field_validator("sender", "recipient")
    @classmethod
    def _validate_email_shape(cls, value: str) -> str:
        cleaned = value.strip()
        if "@" not in cleaned or cleaned.startswith("@") or cleaned.endswith("@"):
            raise ValueError(f"Invalid email address format: {value!r}")
        return cleaned

    @field_validator("account_id", "endpoint_base")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            raise ValueError("Configuration value must not be empty")
        return cleaned

    @property
    def send_url(self) -> str:
        return f"{self.endpoint_base}/accounts/{self.account_id}/email/sending/send"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> CloudflareEmailConfig:
        source = os.environ if env is None else env
        missing = [
            key
            for key in (
                "CF_ACCOUNT_ID",
                "CF_EMAIL_API_TOKEN",
                "CF_EMAIL_FROM",
                "EVOLITH_NOTIFY_EMAIL",
            )
            if not source.get(key, "").strip()
        ]
        if missing:
            joined = ", ".join(missing)
            raise ValueError(
                f"Missing required Cloudflare Email environment variables: {joined}. "
                "Configure them in your local chmod-600 secrets file (never commit secrets to git)."
            )
        endpoint = source.get("CF_API_BASE_URL", "https://api.cloudflare.com/client/v4").strip()
        timeout_raw = source.get("CF_EMAIL_TIMEOUT_S", "15.0").strip()
        return cls(
            account_id=source["CF_ACCOUNT_ID"].strip(),
            api_token=SecretStr(source["CF_EMAIL_API_TOKEN"].strip()),
            sender=source["CF_EMAIL_FROM"].strip(),
            recipient=source["EVOLITH_NOTIFY_EMAIL"].strip(),
            endpoint_base=endpoint or "https://api.cloudflare.com/client/v4",
            timeout_s=float(timeout_raw or "15.0"),
        )


class EmailMessage(BaseModel):
    """Structured outbound email payload."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    html: str | None = None


class EmailDeliveryReceipt(BaseModel):
    """Sanitized delivery receipt (never contains credentials)."""

    model_config = ConfigDict(extra="forbid")

    delivered: bool
    dry_run: bool
    http_status: int
    endpoint: str
    sender: str
    recipient: str
    subject: str
    response_body: dict[str, Any] = Field(default_factory=dict)
    error: str = ""


def _render_simple_html(subject: str, text: str) -> str:
    escaped_title = escape(subject)
    escaped_body = escape(text)
    return (
        "<!doctype html><html><body style=\"font-family:monospace;padding:12px;"
        "background:#f8fafc;color:#0f172a;\">"
        f"<h3 style=\"margin:0 0 10px 0;\">{escaped_title}</h3>"
        f"<pre style=\"background:#ffffff;border:1px solid #cbd5e1;border-radius:6px;"
        f"padding:12px;white-space:pre-wrap;line-height:1.45;\">{escaped_body}</pre>"
        "</body></html>"
    )


class CloudflareEmailNotifier:
    """Thin stdlib HTTP client for Cloudflare Email Service."""

    def __init__(self, config: CloudflareEmailConfig) -> None:
        self.config = config

    def build_payload(self, message: EmailMessage) -> dict[str, str]:
        html_body = (
            message.html
            if message.html is not None
            else _render_simple_html(message.subject, message.text)
        )
        return {
            "to": self.config.recipient,
            "from": self.config.sender,
            "subject": message.subject,
            "text": message.text,
            "html": html_body,
        }

    def send(self, message: EmailMessage, *, dry_run: bool = False) -> EmailDeliveryReceipt:
        payload = self.build_payload(message)
        if dry_run:
            return EmailDeliveryReceipt(
                delivered=False,
                dry_run=True,
                http_status=0,
                endpoint=self.config.send_url,
                sender=self.config.sender,
                recipient=self.config.recipient,
                subject=message.subject,
                response_body={"dry_run_payload_keys": sorted(payload)},
            )

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.config.send_url,
            data=body_bytes,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_token.get_secret_value()}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "evolith-ops-notifier/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                status = int(resp.status)
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = _safe_json_dict(raw)
            cf_ok = bool(parsed.get("success", True)) if parsed else True
            delivered = (200 <= status < 300) and cf_ok
            err_msg = "" if delivered else f"Cloudflare API reported failure: {raw[:300]}"
            return EmailDeliveryReceipt(
                delivered=delivered,
                dry_run=False,
                http_status=status,
                endpoint=self.config.send_url,
                sender=self.config.sender,
                recipient=self.config.recipient,
                subject=message.subject,
                response_body=parsed,
                error=err_msg,
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            return EmailDeliveryReceipt(
                delivered=False,
                dry_run=False,
                http_status=int(exc.code),
                endpoint=self.config.send_url,
                sender=self.config.sender,
                recipient=self.config.recipient,
                subject=message.subject,
                response_body=_safe_json_dict(err_body),
                error=f"HTTP {exc.code}: {err_body}",
            )
        except Exception as exc:
            return EmailDeliveryReceipt(
                delivered=False,
                dry_run=False,
                http_status=0,
                endpoint=self.config.send_url,
                sender=self.config.sender,
                recipient=self.config.recipient,
                subject=message.subject,
                error=f"{type(exc).__name__}: {exc}",
            )


def _safe_json_dict(raw: str) -> dict[str, Any]:
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw[:300]} if raw else {}
    return loaded if isinstance(loaded, dict) else {"value": loaded}


def format_candidate_accepted_email(
    *,
    candidate_id: str,
    speedup: float,
    output_tps: float | None = None,
    tpot_ms: float | None = None,
    ttft_ms: float | None = None,
    zstep_branch: str = "",
    xengine_branch: str = "",
    pr_urls: list[str] | None = None,
    ci_passed: bool = True,
) -> EmailMessage:
    """Format a compact mobile-readable email when an Evolith candidate is promoted."""
    status_tag = "CI PASS" if ci_passed else "CI FAIL"
    subject = f"[Evolith] {candidate_id} ({speedup:.2f}x) — {status_tag}"
    lines = [
        f"Candidate : {candidate_id}",
        f"Speedup   : {speedup:.3f}x vs incumbent",
        f"CI Status : {status_tag}",
    ]
    if output_tps is not None:
        lines.append(f"Output TPS: {output_tps:.2f} tok/s")
    if tpot_ms is not None:
        lines.append(f"Mean TPOT : {tpot_ms:.2f} ms")
    if ttft_ms is not None:
        lines.append(f"Med TTFT  : {ttft_ms:.2f} ms")
    if zstep_branch:
        lines.append(f"zstep br  : {zstep_branch}")
    if xengine_branch:
        lines.append(f"XEngine br: {xengine_branch}")
    for url in pr_urls or []:
        lines.append(f"PR        : {url}")
    lines.append("")
    lines.append("Next step on phone SSH: run `evo-status` to inspect or merge PR.")
    return EmailMessage(subject=subject, text="\n".join(lines))


def format_release_published_email(
    *,
    engine: str,
    backend: str,
    tag: str,
    image_ref: str,
    mirror_ref: str,
    git_sha: str,
    status: str,
) -> EmailMessage:
    """Format a compact release receipt email after public Docker publishing."""
    subject = f"[Evolith Release] {engine}:{tag}-{backend} — {status}"
    lines = [
        f"Status    : {status}",
        f"Engine    : {engine}",
        f"Backend   : {backend}",
        f"Tag       : {tag}",
        f"Git SHA   : {git_sha[:12]}",
        f"Image     : {image_ref}",
    ]
    if mirror_ref:
        lines.append(f"Mirror    : {mirror_ref}")
    return EmailMessage(subject=subject, text="\n".join(lines))


def format_ops_alert_email(
    *,
    stage: str,
    summary: str,
    detail: str = "",
) -> EmailMessage:
    """Format an operational failure or attention-needed email."""
    subject = f"[Evolith Alert] {stage}: {summary[:80]}"
    lines = [f"Stage  : {stage}", f"Summary: {summary}"]
    if detail:
        lines.extend(["", detail[:2000]])
    return EmailMessage(subject=subject, text="\n".join(lines))

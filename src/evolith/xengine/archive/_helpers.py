from __future__ import annotations

import hashlib
import json
import re
import sqlite3

_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("plane", "TEXT NOT NULL DEFAULT 'l2_scheduler'"),
    ("niche_key", "TEXT NOT NULL DEFAULT '(plane=auto,target=deepseek_v41)'"),
    ("changed_lines", "INTEGER NOT NULL DEFAULT 0"),
    ("changed_files", "TEXT NOT NULL DEFAULT '[]'"),
    ("hypothesis", "TEXT NOT NULL DEFAULT ''"),
    ("patch_summary", "TEXT NOT NULL DEFAULT ''"),
    ("metric_delta", "TEXT NOT NULL DEFAULT ''"),
    ("screen_gain", "REAL NOT NULL DEFAULT 0"),
    ("net_gate_ratio", "REAL NOT NULL DEFAULT 1"),
    ("stage", "TEXT NOT NULL DEFAULT 'propose'"),
    ("baseline_hash", "TEXT NOT NULL DEFAULT ''"),
    ("upstream_sha", "TEXT NOT NULL DEFAULT ''"),
    ("origin", "TEXT NOT NULL DEFAULT 'proposer'"),
    ("frozen_run_sha256", "TEXT NOT NULL DEFAULT ''"),
    ("gate_contract_sha256", "TEXT NOT NULL DEFAULT ''"),
    ("gpu_hours", "REAL NOT NULL DEFAULT 0"),
    ("repair_of", "TEXT NOT NULL DEFAULT ''"),
    ("composition_key", "TEXT NOT NULL DEFAULT ''"),
    ("primitive_id", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_backend", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_api_base", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_serving_engine", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_engine_sha", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_engine_image_digest", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_engine_instance_id", "TEXT NOT NULL DEFAULT ''"),
    ("proposer_self_hosted_verified", "INTEGER NOT NULL DEFAULT 0"),
    ("proposer_completion_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("proposer_prompt_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("proposer_wall_s", "REAL NOT NULL DEFAULT 0"),
    ("proposer_decode_tok_s", "REAL"),
    ("proposer_ttft_ms", "REAL"),
    ("target_segment", "TEXT NOT NULL DEFAULT ''"),
    ("expected_cut_us", "REAL"),
    ("theoretical_floor_us", "REAL"),
)


def compute_patch_stack_hash(patches: list[bytes]) -> str:
    """Compute a deterministic SHA256 digest of the ordered accepted patch stack."""
    hasher = hashlib.sha256()
    for patch in patches:
        hasher.update(len(patch).to_bytes(8, "big"))
        hasher.update(patch)
    return hasher.hexdigest()


_NOISE_TAIL_TOKENS: tuple[str, ...] = (
    "{",
    "}",
    "[",
    "]",
    "},",
    "],",
)
_EXCEPTION_KEYWORDS: tuple[str, ...] = (
    "traceback (most recent call last)",
    "runtimeerror:",
    "typeerror:",
    "valueerror:",
    "assertionerror",
    "indexerror:",
    "keyerror:",
    "attributeerror:",
    "cuda error",
    "panicked at",
    "error[e",
    "error:",
)
_ROOT_CAUSE_KEYWORDS: tuple[str, ...] = (
    "exact_token_match_rate",
    "violated cross-mode invariance",
    "logit drift",
    "mismatch",
    "regressed",
    "leak",
    "failed",
)


def _is_noise_tail_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped in _NOISE_TAIL_TOKENS:
        return True
    if stripped.startswith("TRITON_RECOMPILATIONS=0"):
        return True
    lower = stripped.lower()
    if re.match(r'^"[^"\n]+"\s*:', stripped) and not any(kw in lower for kw in _EXCEPTION_KEYWORDS):
        return True
    return False


def _summarize_failure_reason(raw: str, max_chars: int = 360) -> str:
    """
    Distills multi-kilobyte remote compiler/progress logs into a concise single-line
    root cause preserving diagnostic exception/assertion lines instead of trailing
    JSON braces or `TRITON_RECOMPILATIONS=0` teardown banners (full log stays in `failure.json`).
    """
    text = raw.strip()
    if not text:
        return "None"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 2 and len(text) <= max_chars:
        return " | ".join(lines)
    head = (
        lines[0].split(":", 1)[0].strip()
        if lines[0].startswith("Remote benchmark")
        else lines[0][:100]
    )
    body = lines[1:]
    diagnostic_hits: list[str] = []
    for kw_group in (_EXCEPTION_KEYWORDS, _ROOT_CAUSE_KEYWORDS):
        for line in reversed(body):
            if _is_noise_tail_line(line):
                continue
            lower = line.lower()
            if any(kw in lower for kw in kw_group) and line not in diagnostic_hits:
                diagnostic_hits.append(line)
            if len(diagnostic_hits) >= 2:
                break
        if diagnostic_hits:
            break

    if diagnostic_hits:
        tail = " ; ".join(reversed(diagnostic_hits))
    else:
        fallback_candidates: list[str] = []
        for line in reversed(body):
            if _is_noise_tail_line(line):
                continue
            if line not in fallback_candidates:
                fallback_candidates.append(line)
            if len(fallback_candidates) >= 3:
                break
        if fallback_candidates:
            tail = " ; ".join(reversed(fallback_candidates))
        else:
            tail = " ; ".join(body[-2:])
    combined = f"{head}: {tail}" if tail and tail != head else head
    return combined[:max_chars]


def read_research_history(db: sqlite3.Connection, scope: str, limit: int) -> list[dict]:
    rows = db.execute(
        """SELECT c.candidate_id, c.status, c.niche_key, f.plan,
            (SELECT detail FROM candidate_events e WHERE e.candidate_id=c.candidate_id
             AND event_type='public_screen' ORDER BY event_id DESC LIMIT 1) AS screen,
            (SELECT detail FROM candidate_events e WHERE e.candidate_id=c.candidate_id
             AND event_type='retry_condition' ORDER BY event_id DESC LIMIT 1) AS lesson
           FROM research_forecasts f JOIN candidates c USING(candidate_id)
           WHERE f.scope=? ORDER BY c.generation DESC,c.candidate_id DESC LIMIT ?""",
        (scope, limit),
    )
    result = []
    for row in rows:
        item = dict(row)
        item["plan"] = json.loads(item["plan"])
        item.update(json.loads(item.pop("screen") or "{}"))
        lesson = item.pop("lesson")
        if lesson and item["status"] != "accepted":
            item.update(json.loads(lesson))
        expected = item["plan"].get("expected_screen_gain")
        if expected is not None and item.get("screen_gain") is not None:
            item["error"] = item["screen_gain"] - expected
            aa = item["plan"].get("diagnostics", {}).get("aa")
            if aa:
                item["inside_aa_range"] = abs(item["screen_gain"]) <= aa["max_abs_gain"]
        result.append(item)
    return result


def is_evalith_origin(origin: object) -> bool:
    return str(origin or "").strip().casefold().startswith("evalith")

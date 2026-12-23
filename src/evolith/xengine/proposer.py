from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from evolith.xengine.evokernels import patch_touches_evokernels, translate_patch
from evolith.xengine.shadow_calibration import (
    ProposerSessionAttestation,
    extract_proposer_attestation_from_http,
    is_external_commercial_api_base,
)
from evolith.xengine.task import ProposalMetadata, XEngineRSITask

_ALLOWED_PROPOSER_ENV: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TMPDIR",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CARGO_HOME",
        "RUSTUP_HOME",
        "UV_CACHE_DIR",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "KIMI_BASE_URL",
        "KIMI_MODEL_NAME",
        "AGY_ADC_AUTH",
    }
)
_PROPOSAL_JSON_RE = re.compile(r"EVOLITH_PROPOSAL_JSON\s*:\s*(\{.*\})")


def _build_safe_proposer_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ALLOWED_PROPOSER_ENV}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def parse_proposal_metadata(
    output: str,
    changed_files: tuple[str, ...] = (),
    changed_lines: int = 0,
) -> ProposalMetadata:
    default_summary = (
        f"{', '.join(changed_files)} ({changed_lines} LOC)" if changed_files else "Source patch"
    )
    matches = _PROPOSAL_JSON_RE.findall(output)
    if matches:
        try:
            raw = json.loads(matches[-1])
            if isinstance(raw, dict):
                def number(key: str) -> float | None:
                    value = raw.get(key)
                    if not isinstance(value, (int, float)) or isinstance(value, bool):
                        return None
                    val_f = float(value)
                    if not -1e308 <= val_f <= 1e308:
                        return None
                    return val_f

                gain = number("expected_screen_gain")
                return ProposalMetadata(
                    hypothesis=str(raw.get("hypothesis") or "").strip()
                    or "Focused runtime/kernel throughput optimization",
                    niche_key=str(
                        raw.get("niche_key")
                        or raw.get("niche")
                        or "(plane=auto,target=deepseek_v41)"
                    ).strip(),
                    patch_summary=str(
                        raw.get("patch_summary") or raw.get("summary") or default_summary
                    ).strip(),
                    target_segment=str(raw.get("target_segment") or "").strip(),
                    expected_screen_gain=gain if gain is not None and gain >= -1 else None,
                    expected_cut_us=number("expected_cut_us"),
                    theoretical_floor_us=number("theoretical_floor_us"),
                )
        except ValueError:
            pass

    # Fallback: extract first concise meaningful line from proposer output
    hypothesis = "Focused runtime/kernel throughput optimization"
    for line in output.splitlines():
        cleaned = line.strip().lstrip("•*- ").strip()
        if 15 <= len(cleaned) <= 220 and not cleaned.startswith(("EVOLITH_", "{", "}")):
            hypothesis = cleaned
            break
    return ProposalMetadata(
        hypothesis=hypothesis,
        niche_key="(plane=auto,target=deepseek_v41)",
        patch_summary=default_summary,
    )


class KimiCodeProposer:
    def __init__(self, task: XEngineRSITask, executable: str = "kimi") -> None:
        self.task = task
        self.executable = executable
        self.last_attestation: ProposerSessionAttestation | None = None

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        import signal

        t0 = time.monotonic()
        env = _build_safe_proposer_env()
        evidence_dir.mkdir(parents=True, exist_ok=True)
        log_path = evidence_dir / "proposer.log"
        # Write directly to proposer.log instead of a pipe so backgrounded hook helpers
        # (e.g. terminal badge daemons) inheriting FDs cannot block pipe EOF after kimi exits.
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                [self.executable, "-p", prompt],
                cwd=candidate_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
            try:
                returncode = proc.wait(timeout=self.task.local_timeout_sec)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5)
                raise
        wall_s = max(0.0, time.monotonic() - t0)
        self.last_attestation = ProposerSessionAttestation(
            proposer_backend="kimi",
            api_base=os.environ.get("KIMI_BASE_URL", ""),
            serving_engine="kimi",
            endpoint_verified=False,
            propose_wall_s=round(wall_s, 6),
        )
        (evidence_dir / "proposer-telemetry.json").write_text(
            self.last_attestation.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        output = log_path.read_text(encoding="utf-8", errors="replace")
        if returncode:
            raise RuntimeError(f"Kimi proposer exited {returncode}")
        return output


_DEFAULT_TARGET_MODEL_SENTINELS = frozenset(
    {
        "deepseek-v4.1-flash",
        "deepseek-v4.1-flash-1214",
        "deepseek-ai/deepseek-v4.1-flash",
        "deepseek-ai/deepseek-v4.1-flash-1214",
    }
)


def _is_target_workload_model_sentinel(model: str) -> bool:
    return model.strip().lower() in _DEFAULT_TARGET_MODEL_SENTINELS


class AgyCodeProposer:
    """Headless Antigravity CLI (`agy -p`) proposer for autonomous XEngine RSI rounds."""

    def __init__(self, task: XEngineRSITask, executable: str = "agy") -> None:
        self.task = task
        self.executable = executable
        self.last_attestation: ProposerSessionAttestation | None = None

    def _build_cmd(self, prompt: str) -> list[str]:
        cmd = [
            self.executable,
            "-p",
            prompt,
            "--dangerously-skip-permissions",
            "--output-format",
            "text",
            "--print-timeout",
            f"{self.task.local_timeout_sec}s",
        ]
        model = (self.task.proposer_model or "").strip()
        if model and not _is_target_workload_model_sentinel(model):
            cmd.extend(["--model", model])
        return cmd

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        import signal

        t0 = time.monotonic()
        env = _build_safe_proposer_env()
        evidence_dir.mkdir(parents=True, exist_ok=True)
        log_path = evidence_dir / "proposer.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                self._build_cmd(prompt),
                cwd=candidate_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
            try:
                returncode = proc.wait(timeout=self.task.local_timeout_sec + 30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5)
                raise
        wall_s = max(0.0, time.monotonic() - t0)
        self.last_attestation = ProposerSessionAttestation(
            proposer_backend="agy",
            serving_engine="agy",
            endpoint_verified=False,
            propose_wall_s=round(wall_s, 6),
        )
        (evidence_dir / "proposer-telemetry.json").write_text(
            self.last_attestation.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        output = log_path.read_text(encoding="utf-8", errors="replace")
        if returncode:
            raise RuntimeError(f"Agy proposer exited {returncode}")
        return output


class PatchProposer:
    """Direct patch-submission proposer without spawning external CLI agents.

    Applies a unified git diff inside Evolith's isolated candidate sandbox so
    every submitted patch still passes 100% of Coordinator allowlist, Spec-Pin,
    RedTeam, Exhaustive Dispatch Verifier, local Cargo/Ruff/Pytest, SHA-256
    freeze, 8xGPU screen, and 3-round interleaved verify gates.
    """

    def __init__(
        self,
        patch_path: Path,
        *,
        hypothesis: str,
        niche_key: str = "(plane=auto,target=deepseek_v41)",
        patch_summary: str = "",
    ) -> None:
        self.patch_path = Path(patch_path).expanduser().resolve()
        self.hypothesis = hypothesis.strip()
        self.niche_key = niche_key.strip() or "(plane=auto,target=deepseek_v41)"
        self.patch_summary = patch_summary.strip()

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        if not self.patch_path.is_file():
            raise FileNotFoundError(f"Patch file not found: {self.patch_path}")
        patch_bytes = self.patch_path.read_bytes()
        if not patch_bytes.strip():
            raise ValueError(f"Patch file is empty: {self.patch_path}")

        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        if patch_touches_evokernels(patch_bytes, incoming=True):
            (evidence_dir / "submitted.evokernels.patch").write_bytes(patch_bytes)
            patch_bytes = translate_patch(patch_bytes, candidate_dir=candidate_dir)

        check = subprocess.run(
            ["git", "apply", "--check", "-"],
            input=patch_bytes,
            cwd=candidate_dir,
            capture_output=True,
        )
        if check.returncode != 0:
            err = check.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git apply --check failed: {err}")

        applied = subprocess.run(
            ["git", "apply", "-"],
            input=patch_bytes,
            cwd=candidate_dir,
            capture_output=True,
        )
        if applied.returncode != 0:
            err = applied.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git apply failed: {err}")

        payload = {
            "hypothesis": self.hypothesis,
            "niche_key": self.niche_key,
            "patch_summary": self.patch_summary,
        }
        output = (
            f"Direct PatchProposer applied {self.patch_path.name} ({len(patch_bytes)} bytes)\n"
            f"EVOLITH_PROPOSAL_JSON: {json.dumps(payload, ensure_ascii=False)}\n"
        )
        (evidence_dir / "proposer.log").write_text(output, encoding="utf-8")
        return output


_FENCED_DIFF_RE = re.compile(
    r"^```(?:diff|patch)?[ \t]*\r?\n(diff --git .*?)(?:\r?\n)^```[ \t]*$",
    flags=re.DOTALL | re.MULTILINE,
)
_RAW_DIFF_RE = re.compile(
    r"(^diff --git .*?)(?=^EVOLITH_PROPOSAL_JSON\s*:|\Z)",
    flags=re.DOTALL | re.MULTILINE,
)

_SELF_HOSTED_SYSTEM_PROMPT = (
    "You are Evolith's Self-Referential Inference Engine Optimizer. "
    "Output EITHER exact search/replace edit blocks:\n"
    "FILE: <relative/path/to/file>\n"
    "<<<<<<< SEARCH\n"
    "<exact existing lines>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE\n"
    "OR a clean unified git diff (`diff --git a/... b/...`) inside a ```diff``` fenced block, "
    "followed on the final line by:\n"
    'EVOLITH_PROPOSAL_JSON: {"hypothesis": "...", "niche_key": "...", "patch_summary": "...", '
    '"target_segment": "...", "expected_cut_us": null, "theoretical_floor_us": null, "expected_screen_gain": null}\n'
    "When the prompt offers the Optional Stage-1 Scout Probe Protocol and you want hardware "
    "measurements first, you may instead emit ONLY a read-only Python script fenced with exact "
    "markers `EVOLITH_SCOUT_PROBE_BEGIN` and `EVOLITH_SCOUT_PROBE_END` (accepting `--output <path>`).\n"
    "Never modify files outside the allowlisted roots."
)

_SEARCH_REPLACE_TOKEN_RE = re.compile(
    r"(?:^|\n)(?:"
    r"FILE:\s*([^\r\n]+)"
    r"|<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>> REPLACE"
    r")",
    flags=re.DOTALL,
)


def apply_search_replace_blocks(candidate_dir: Path, response_text: str) -> int:
    """Applies one or more `<<<<<<< SEARCH ... >>>>>>> REPLACE` blocks per `FILE: <path>` header."""
    edits: list[tuple[str, str, str]] = []
    current_rel: str | None = None
    for match in _SEARCH_REPLACE_TOKEN_RE.finditer(response_text):
        file_hdr = match.group(1)
        if file_hdr is not None:
            current_rel = file_hdr.strip().strip("`\"'")
            continue
        if not current_rel:
            raise RuntimeError("SEARCH/REPLACE block missing preceding `FILE: <path>` header")
        edits.append((current_rel, match.group(2), match.group(3)))

    if not edits:
        return 0
    root_resolved = candidate_dir.resolve()
    applied = 0
    for rel, search_body, replace_body in edits:
        target = (candidate_dir / rel).resolve()
        if root_resolved not in target.parents or not target.is_file():
            raise RuntimeError(f"SEARCH/REPLACE target `{rel}` is invalid or missing")
        original = target.read_text(encoding="utf-8")
        if search_body not in original:
            raise RuntimeError(
                f"SEARCH block did not match verbatim in `{rel}` (first line: {search_body.splitlines()[:1]})"
            )
        if original.count(search_body) > 1:
            raise RuntimeError(
                f"SEARCH block matched multiple locations in `{rel}`; include more context"
            )
        updated = original.replace(search_body, replace_body, 1)
        target.write_text(updated, encoding="utf-8")
        applied += 1
    return applied


def extract_unified_diff(response_text: str) -> bytes:
    """Extracts a `git apply`-ready unified diff without stripping blank context spaces."""
    fenced = _FENCED_DIFF_RE.findall(response_text)
    raw_diff = "\n".join(block.lstrip("\r\n").rstrip("\r\n") for block in fenced if block.strip())
    if not raw_diff:
        raw_match = _RAW_DIFF_RE.search(response_text)
        if raw_match:
            raw_diff = raw_match.group(1)
    # Preserve trailing single-space lines (`" \n"`) that represent unchanged blank lines
    cleaned = raw_diff.lstrip("\r\n").rstrip("\r\n")
    if not cleaned.strip():
        raise ValueError("Model completion did not contain a `diff --git` unified patch")
    return (cleaned + "\n").encode("utf-8")


def _collect_apc_aligned_context(
    candidate_dir: Path,
    allowed_roots: tuple[str, ...],
    max_file_chars: int = 120_000,
    max_total_chars: int = 400_000,
) -> str:
    """
    Serializes allowlisted parent source files in deterministic sorted order so
    consecutive RSI generations share an identical token prefix on `xengine` APC
    (`64`/`128`-token nodes) and Nebula `NEBULA_KV_HASH_SEED` affinity routing.
    """
    chunks: list[str] = ["[Parent Source Snapshot — Deterministic APC Prefix]"]
    used = 0
    explicit_files: list[Path] = []
    dir_files: list[Path] = []
    for rel in sorted(allowed_roots):
        target = candidate_dir / rel
        if target.is_file():
            explicit_files.append(target)
        elif target.is_dir():
            dir_files.extend(
                sorted(
                    p
                    for p in target.rglob("*")
                    if p.is_file() and p.suffix in {".py", ".rs", ".cu", ".cuh", ".cpp", ".h"}
                )
            )
    # Include explicit allowlisted files before expanding directories so primary
    # files (e.g. `shm_allreduce.py`) are never starved by large sibling dirs.
    files: list[Path] = [*explicit_files, *dir_files]
    seen: set[str] = set()
    for path in files:
        rel_str = path.relative_to(candidate_dir).as_posix()
        if rel_str in seen or rel_str.startswith("worker/tests/"):
            continue
        seen.add(rel_str)
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_file_chars:
            cut_idx = text.rfind("\n", 0, max_file_chars)
            prefix = text[: cut_idx + 1] if cut_idx >= 0 else text[:max_file_chars]
            kept_lines = prefix.count("\n")
            total_lines = text.count("\n") + (0 if text.endswith("\n") else 1)
            snippet = f"{prefix}# ... [TRUNCATED AT LINE {kept_lines} OF {total_lines}] ...\n"
        else:
            snippet = text
        block = f"=== FILE: {rel_str} ===\n{snippet}\n"
        if used + len(block) > max_total_chars:
            continue
        chunks.append(block)
        used += len(block)
    return "\n".join(chunks)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _strip_reasoning_tags(text: str) -> str:
    """Strip inline `<think>...</think>` reasoning blocks emitted by reasoning LLMs."""
    cleaned = _THINK_TAG_RE.sub("", text)
    # Handle truncated unclosed `<think>` prefix if closing tag appears later or not at all
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    return cleaned.strip()


class OpenAICompatibleProposer:
    """
    Self-Referential Ignition proposer targeting a live OpenAI-compatible endpoint
    such as `xengine serve` (`--enable-prefix-caching --speculative-method dspark|mtp|ngram`)
    or `nebula-gateway` (`/v1/chat/completions`).
    """

    def __init__(
        self,
        task: XEngineRSITask,
        *,
        api_base: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        presence_penalty: float = 0.6,
        enable_thinking: bool | None = None,
        transport: httpx.BaseTransport | None = None,
        probe_engine_metadata: bool | None = None,
    ) -> None:
        self.task = task
        self.api_base = (api_base or task.proposer_api_base).rstrip("/")
        self.model = model or task.proposer_model
        self.api_key = (
            api_key if api_key is not None else os.environ.get("EVOLITH_PROPOSER_API_KEY", "")
        )
        if max_tokens is not None:
            self.max_tokens = max_tokens
        else:
            raw_max = os.environ.get("EVOLITH_PROPOSER_MAX_TOKENS", "").strip()
            self.max_tokens = int(raw_max) if raw_max.isdigit() and int(raw_max) > 0 else 32768
        self.reasoning_effort: str | None = (
            os.environ.get("EVOLITH_PROPOSER_REASONING_EFFORT", "").strip() or None
        )
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        if enable_thinking is not None:
            self.enable_thinking: bool | None = enable_thinking
        else:
            raw_think = os.environ.get("EVOLITH_PROPOSER_ENABLE_THINKING", "").strip().lower()
            self.enable_thinking = False if raw_think in {"0", "false", "no", "off"} else None
        self.transport = transport
        self.probe_engine_metadata = (
            (transport is None) if probe_engine_metadata is None else bool(probe_engine_metadata)
        )
        self.last_attestation: ProposerSessionAttestation | None = None

    def _probe_engine_metadata(self, client: httpx.Client, headers: dict[str, str]) -> dict[str, Any]:
        """Best-effort fail-closed engine identity probe (`/version` or `/health`)."""
        if is_external_commercial_api_base(self.api_base):
            return {}
        parsed = urlparse(self.api_base)
        if not parsed.scheme or not parsed.netloc:
            return {}
        origin = f"{parsed.scheme}://{parsed.netloc}"
        probe_headers = {k: v for k, v in headers.items() if k.lower() == "authorization"}
        for probe_url in (f"{origin}/version", f"{origin}/health"):
            try:
                r = client.get(probe_url, headers=probe_headers, timeout=2.0)
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict):
                        return data
            except Exception:
                continue
        return {}

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        static_snapshot = _collect_apc_aligned_context(candidate_dir, self.task.allowed_roots)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, object] = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "presence_penalty": self.presence_penalty,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": _SELF_HOSTED_SYSTEM_PROMPT},
                {"role": "user", "content": f"{static_snapshot}\n\n{prompt}"},
            ],
        }
        if self.reasoning_effort is not None:
            if "deepseek" in self.api_base.lower() or "deepseek" in self.model.lower():
                payload["effort"] = self.reasoning_effort
            else:
                payload["reasoning_effort"] = self.reasoning_effort
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        url = f"{self.api_base}/chat/completions"
        t0 = time.monotonic()
        self.last_attestation = None
        try:
            with httpx.Client(
                timeout=float(self.task.local_timeout_sec),
                transport=self.transport,
            ) as client:
                resp = client.post(url, headers=headers, json=payload)
                wall_s = max(0.0, time.monotonic() - t0)
                parsed_body: dict[str, Any] | None = None
                try:
                    raw_json = resp.json()
                    if isinstance(raw_json, dict):
                        parsed_body = raw_json
                except ValueError:
                    parsed_body = None
                probe_data: dict[str, Any] | None = None
                if self.probe_engine_metadata and not is_external_commercial_api_base(self.api_base):
                    probe_data = self._probe_engine_metadata(client, headers) or None
                # Per XEngine#129: inference response must attest its own inline identity;
                # an independent /version probe is used only for conflict cross-checking, never backfill.
                attestation = extract_proposer_attestation_from_http(
                    proposer_backend=self.task.proposer_backend,
                    api_base=self.api_base,
                    headers=resp.headers,
                    response_body=parsed_body if parsed_body is not None else {},
                    probe_payload=probe_data,
                    propose_wall_s=wall_s,
                )
                self.last_attestation = attestation
                (evidence_dir / "proposer-telemetry.json").write_text(
                    attestation.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                resp.raise_for_status()
                body = parsed_body if parsed_body is not None else resp.json()
        except Exception:
            if self.last_attestation is None:
                wall_s = max(0.0, time.monotonic() - t0)
                self.last_attestation = ProposerSessionAttestation(
                    proposer_backend=self.task.proposer_backend.strip().lower(),
                    api_base=self.api_base,
                    endpoint_verified=False,
                    propose_wall_s=round(wall_s, 6),
                    session_outcome="failed",
                )
                (evidence_dir / "proposer-telemetry.json").write_text(
                    self.last_attestation.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
            raise

        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError("OpenAI proposer response missing `choices[0]`")
        content = str((choices[0].get("message") or {}).get("content") or "")
        (evidence_dir / "proposer.log").write_text(content, encoding="utf-8")
        visible = _strip_reasoning_tags(content)
        if not visible:
            raise RuntimeError("OpenAI proposer returned empty visible completion")

        if (
            "Optional Stage-1 Scout Probe Protocol" in prompt
            and "EVOLITH_SCOUT_PROBE_BEGIN" in visible
            and "EVOLITH_SCOUT_PROBE_END" in visible
        ):
            return visible

        if apply_search_replace_blocks(candidate_dir, visible) > 0:
            return visible

        patch_bytes = extract_unified_diff(visible)
        check = subprocess.run(
            ["git", "apply", "--check", "-"],
            input=patch_bytes,
            cwd=candidate_dir,
            capture_output=True,
        )
        if check.returncode != 0:
            err = check.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"OpenAI proposer diff failed `git apply --check`: {err}")

        applied = subprocess.run(
            ["git", "apply", "-"],
            input=patch_bytes,
            cwd=candidate_dir,
            capture_output=True,
        )
        if applied.returncode != 0:
            err = applied.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"OpenAI proposer diff failed `git apply`: {err}")

        return visible


class GeminiProposer:
    """Gemini `generateContent` proposer (e.g. `gemini-4-neon`) using `x-goog-api-key`."""

    def __init__(
        self,
        task: XEngineRSITask,
        *,
        api_base: str = "https://generativelanguage.googleapis.com/v1beta",
        model: str | None = None,
        api_key: str | None = None,
        max_output_tokens: int = 32768,
        thinking_level: str | None = "MEDIUM",
        include_apc_snapshot: bool = True,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.task = task
        base = api_base.rstrip("/")
        if task.proposer_api_base and "googleapis.com" in task.proposer_api_base:
            base = task.proposer_api_base.rstrip("/")
        self.api_base = base
        task_prop = (task.proposer_model or "").strip()
        if model:
            raw_model = model.strip()
        elif task_prop and not _is_target_workload_model_sentinel(task_prop):
            raw_model = task_prop
        else:
            raw_model = "gemini-4-neon"
        self.model = raw_model.removeprefix("models/")
        self.api_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("GEMINI_API_KEY") or os.environ.get("EVOLITH_PROPOSER_API_KEY", "")
            )
        )
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.include_apc_snapshot = include_apc_snapshot
        self.transport = transport
        self.last_attestation: ProposerSessionAttestation | None = None

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        if not self.api_key:
            raise RuntimeError("GeminiProposer requires GEMINI_API_KEY or EVOLITH_PROPOSER_API_KEY")
        t0 = time.monotonic()
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        user_body = prompt
        if self.include_apc_snapshot:
            static_snapshot = _collect_apc_aligned_context(candidate_dir, self.task.allowed_roots)
            user_body = f"{static_snapshot}\n\n{prompt}"

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        gen_cfg: dict[str, object] = {
            "temperature": 0.1,
            "maxOutputTokens": self.max_output_tokens,
        }
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {
                "thinkingLevel": self.thinking_level,
                "includeThoughts": True,
            }

        payload = {
            "systemInstruction": {"parts": [{"text": _SELF_HOSTED_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_body}]}],
            "generationConfig": gen_cfg,
        }

        visible_parts: list[str] = []
        finish_reason = ""
        if self.transport is not None:
            url = f"{self.api_base}/models/{self.model}:generateContent"
            with httpx.Client(
                timeout=float(self.task.local_timeout_sec), transport=self.transport
            ) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                body = resp.json()
            candidates = body.get("candidates") or []
            if not candidates or not isinstance(candidates[0], dict):
                raise RuntimeError(
                    f"Gemini proposer response missing `candidates[0]`: {str(body)[:300]}"
                )
            cand0 = candidates[0]
            finish_reason = str(cand0.get("finishReason") or "")
            for p in ((cand0.get("content") or {}).get("parts")) or []:
                if isinstance(p, dict) and p.get("text") and not p.get("thought", False):
                    visible_parts.append(str(p.get("text") or ""))
            content = "\n".join(visible_parts)
        else:
            url = f"{self.api_base}/models/{self.model}:streamGenerateContent?alt=sse"
            read_s = max(360.0, float(self.task.local_timeout_sec))
            timeout = httpx.Timeout(connect=30.0, read=read_s, write=30.0, pool=30.0)
            with httpx.Client(timeout=timeout) as client:
                for attempt in range(3):
                    visible_parts.clear()
                    try:
                        with client.stream("POST", url, headers=headers, json=payload) as resp:
                            if (
                                resp.status_code == 400
                                and attempt == 0
                                and "thinkingConfig" in gen_cfg
                            ):
                                gen_cfg.pop("thinkingConfig", None)
                                continue
                            resp.raise_for_status()
                            for raw_line in resp.iter_lines():
                                if raw_line.startswith("data: "):
                                    chunk = json.loads(raw_line[6:])
                                    for c in chunk.get("candidates") or []:
                                        if c.get("finishReason"):
                                            finish_reason = str(c["finishReason"])
                                        for p in ((c.get("content") or {}).get("parts")) or []:
                                            if (
                                                isinstance(p, dict)
                                                and p.get("text")
                                                and not p.get("thought", False)
                                            ):
                                                visible_parts.append(str(p["text"]))
                            break
                    except (httpx.ReadTimeout, httpx.RemoteProtocolError):
                        if attempt >= 2:
                            raise
            content = "".join(visible_parts)

        wall_s = max(0.0, time.monotonic() - t0)
        self.last_attestation = ProposerSessionAttestation(
            proposer_backend="gemini",
            api_base=self.api_base,
            serving_engine="external_gemini",
            endpoint_verified=False,
            propose_wall_s=round(wall_s, 6),
        )
        (evidence_dir / "proposer-telemetry.json").write_text(
            self.last_attestation.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (evidence_dir / "proposer.log").write_text(content, encoding="utf-8")
        if not content.strip():
            raise RuntimeError(
                f"Gemini proposer returned empty visible text (finishReason={finish_reason})"
            )

        if (
            "Optional Stage-1 Scout Probe Protocol" in prompt
            and "EVOLITH_SCOUT_PROBE_BEGIN" in content
            and "EVOLITH_SCOUT_PROBE_END" in content
        ):
            return content

        if apply_search_replace_blocks(candidate_dir, content) > 0:
            return content

        patch_bytes = extract_unified_diff(content)
        check = subprocess.run(
            ["git", "apply", "--check", "-"],
            input=patch_bytes,
            cwd=candidate_dir,
            capture_output=True,
        )
        if check.returncode != 0:
            err = check.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Gemini proposer diff failed `git apply --check`: {err}")

        applied = subprocess.run(
            ["git", "apply", "-"],
            input=patch_bytes,
            cwd=candidate_dir,
            capture_output=True,
        )
        if applied.returncode != 0:
            err = applied.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Gemini proposer diff failed `git apply`: {err}")

        return content


def build_proposer(
    task: XEngineRSITask,
) -> KimiCodeProposer | AgyCodeProposer | OpenAICompatibleProposer | GeminiProposer:
    backend = task.proposer_backend.strip().lower()
    if backend == "kimi":
        return KimiCodeProposer(task)
    if backend == "agy":
        return AgyCodeProposer(task)
    if backend in {"openai", "xengine", "nebula"}:
        return OpenAICompatibleProposer(task)
    if backend == "gemini":
        return GeminiProposer(task)
    raise ValueError(
        f"Unknown proposer_backend `{task.proposer_backend}`; "
        "expected 'kimi', 'agy', 'openai', 'xengine', 'nebula', or 'gemini'"
    )

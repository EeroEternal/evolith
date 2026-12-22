from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest

from evolith.xengine.proposer import (
    AgyCodeProposer,
    GeminiProposer,
    KimiCodeProposer,
    OpenAICompatibleProposer,
    PatchProposer,
    apply_search_replace_blocks,
    build_proposer,
    extract_unified_diff,
    parse_proposal_metadata,
)
from evolith.xengine.task import XEngineRSITask


def make_task(tmp_path: Path, **overrides: object) -> XEngineRSITask:
    values: dict[str, object] = {
        "project_root": tmp_path,
        "source_repo": tmp_path / "source",
    }
    values.update(overrides)
    return XEngineRSITask(**values)  # type: ignore[arg-type]


def fake_kimi(tmp_path: Path, body: str) -> Path:
    executable = tmp_path / "kimi"
    executable.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    executable.chmod(0o755)
    return executable


def test_proposer_runs_in_candidate_and_scrubs_credentials_and_ssh_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = fake_kimi(
        tmp_path,
        """import json
import os
from pathlib import Path
import sys
Path("invocation.json").write_text(json.dumps({
    "cwd": os.getcwd(),
    "args": sys.argv[1:],
    "git_prompt": os.environ.get("GIT_TERMINAL_PROMPT"),
    "credentials": [key for key in os.environ if key in {
        "SSHPASS", "SSH_AUTH_SOCK", "SSH_AGENT_PID", "GIT_SSH_COMMAND",
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "MY_TOKEN", "MY_SECRET",
        "AWS_SECRET_ACCESS_KEY", "PGPASSWORD", "MYSQL_PWD", "DATABASE_URL",
    }],
}))
Path("worker/xengine_worker").mkdir(parents=True)
Path("worker/xengine_worker/runtime_loop.py").write_text("# candidate\\n")
print("candidate ready")
""",
    )
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    for name in (
        "SSHPASS",
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "GIT_SSH_COMMAND",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "MY_TOKEN",
        "MY_SECRET",
        "AWS_SECRET_ACCESS_KEY",
        "PGPASSWORD",
        "MYSQL_PWD",
        "DATABASE_URL",
    ):
        monkeypatch.setenv(name, "do-not-forward")

    output = KimiCodeProposer(make_task(tmp_path), str(executable)).propose(
        candidate, "improve xengine", tmp_path / "evidence"
    )

    invocation = json.loads((candidate / "invocation.json").read_text())
    assert output.strip() == "candidate ready"
    assert invocation["cwd"] == str(candidate)
    assert invocation["args"] == ["-p", "improve xengine"]
    assert invocation["git_prompt"] == "0"
    assert invocation["credentials"] == []
    assert "candidate ready" in (tmp_path / "evidence/proposer.log").read_text()


def test_parse_proposal_metadata_handles_structured_and_fallback_outputs() -> None:
    structured = parse_proposal_metadata(
        'Done.\nEVOLITH_PROPOSAL_JSON: {"hypothesis": "Fuse AllReduce+RMSNorm", "niche_key": "(plane=l1_kernel,focus=ar_norm)", "patch_summary": "Fused AR+Norm"}',
        changed_files=("worker/xengine_worker/kernels_sm120/ar.py",),
        changed_lines=42,
    )
    assert structured.hypothesis == "Fuse AllReduce+RMSNorm"
    assert structured.niche_key == "(plane=l1_kernel,focus=ar_norm)"
    assert structured.patch_summary == "Fused AR+Norm"

    fallback = parse_proposal_metadata(
        "• Eliminate redundant host synchronization in chunked prefill step.",
        changed_files=("worker/xengine_worker/runtime_loop.py",),
        changed_lines=8,
    )
    assert "Eliminate redundant host synchronization" in fallback.hypothesis
    assert "runtime_loop.py (8 LOC)" in fallback.patch_summary


def test_proposer_rejects_nonzero_exit(tmp_path: Path) -> None:
    executable = fake_kimi(tmp_path, "raise SystemExit(7)\n")
    candidate = tmp_path / "candidate"
    candidate.mkdir()

    with pytest.raises(RuntimeError, match="exited 7"):
        KimiCodeProposer(make_task(tmp_path), str(executable)).propose(
            candidate, "prompt", tmp_path / "evidence"
        )


def test_proposer_enforces_timeout(tmp_path: Path) -> None:
    executable = fake_kimi(tmp_path, "import time\ntime.sleep(2)\n")
    candidate = tmp_path / "candidate"
    candidate.mkdir()

    with pytest.raises(subprocess.TimeoutExpired):
        KimiCodeProposer(make_task(tmp_path, local_timeout_sec=1), str(executable)).propose(
            candidate, "prompt", tmp_path / "evidence"
        )


def test_patch_proposer_applies_unified_diff_and_emits_metadata(tmp_path: Path) -> None:
    repo = tmp_path / "candidate"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    target = repo / "worker/xengine_worker/runtime_loop.py"
    target.parent.mkdir(parents=True)
    target.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    target.write_text("x = 2\n", encoding="utf-8")
    diff_bytes = subprocess.run(["git", "diff"], cwd=repo, check=True, capture_output=True).stdout
    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)

    patch_file = tmp_path / "opt.patch"
    patch_file.write_bytes(diff_bytes)

    out = PatchProposer(
        patch_file,
        hypothesis="Overlap device tokens",
        niche_key="(plane=l2_scheduler,focus=dsv41_device_token_overlap)",
        patch_summary="Enable overlap",
    ).propose(repo, "prompt body", tmp_path / "evidence")

    assert target.read_text(encoding="utf-8") == "x = 2\n"
    meta = parse_proposal_metadata(out)
    assert meta.hypothesis == "Overlap device tokens"
    assert meta.niche_key == "(plane=l2_scheduler,focus=dsv41_device_token_overlap)"
    assert meta.patch_summary == "Enable overlap"
    assert (tmp_path / "evidence/prompt.txt").read_text(encoding="utf-8") == "prompt body"


def test_openai_compatible_proposer_sends_apc_prefix_and_applies_diff(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "candidate"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    target = repo / "worker/xengine_worker/runtime_loop.py"
    target.parent.mkdir(parents=True)
    target.write_text("MAX_STEPS = 4\n\n", encoding="utf-8")
    big_first = repo / "crates/xe-scheduler/src/serving.rs"
    big_first.parent.mkdir(parents=True)
    big_first.write_text("fn step() {}\n" * 11_500, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    target.write_text("MAX_STEPS = 8\n\n", encoding="utf-8")
    diff_text = subprocess.run(
        ["git", "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    assert diff_text.endswith(" \n"), "expected trailing blank context line in diff"
    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)

    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "json": json.loads(request.content.decode("utf-8")),
            }
        )
        completion = (
            "Applying speculative graph width increase:\n"
            f"```diff\n{diff_text}```\n"
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Self-hosted xengine proposal", '
            '"niche_key": "(plane=l2_scheduler,focus=spec_decode_verify_graph)", '
            '"patch_summary": "Bump MAX_STEPS"}\n'
        )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": completion}}]},
        )

    task = make_task(
        tmp_path,
        proposer_backend="openai",
        proposer_api_base="http://xengine.local:43537/v1",
        proposer_model="DeepSeek-V4.1-Flash",
    )
    built = build_proposer(task)
    assert isinstance(built, OpenAICompatibleProposer)

    proposer = OpenAICompatibleProposer(
        task,
        api_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    out = proposer.propose(repo, "Optimize runtime_loop", tmp_path / "ev-openai")

    assert target.read_text(encoding="utf-8") == "MAX_STEPS = 8\n\n"
    assert len(captured_requests) == 1
    assert captured_requests[0]["url"] == "http://xengine.local:43537/v1/chat/completions"
    assert captured_requests[0]["auth"] == "Bearer test-key"
    req_json = captured_requests[0]["json"]
    assert isinstance(req_json, dict)
    msgs = req_json["messages"]
    assert "[Parent Source Snapshot — Deterministic APC Prefix]" in msgs[1]["content"]
    assert "[TRUNCATED AT LINE" in msgs[1]["content"]
    assert "=== FILE: worker/xengine_worker/runtime_loop.py ===" in msgs[1]["content"]
    meta = parse_proposal_metadata(out)
    assert meta.hypothesis == "Self-hosted xengine proposal"
    assert extract_unified_diff(out).startswith(b"diff --git ")


def test_openai_compatible_proposer_strips_think_and_applies_search_replace(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "candidate-sr"
    repo.mkdir()
    target = repo / "worker/xengine_worker/runtime_loop.py"
    target.parent.mkdir(parents=True)
    target.write_text("MAX_STEPS = 4\n", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        completion = (
            "<think>\nLet me consider changing MAX_STEPS from 4 to 8.\n</think>\n"
            "FILE: worker/xengine_worker/runtime_loop.py\n"
            "<<<<<<< SEARCH\n"
            "MAX_STEPS = 4\n"
            "=======\n"
            "MAX_STEPS = 8\n"
            ">>>>>>> REPLACE\n"
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Double step window", '
            '"niche_key": "(plane=l2_scheduler,focus=phase_launch_gap)", '
            '"patch_summary": "MAX_STEPS 4->8"}\n'
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": completion}}]})

    task = make_task(
        tmp_path,
        proposer_backend="openai",
        proposer_api_base="http://127.0.0.1:8299/v1",
        proposer_model="qwen35b-a3b",
    )
    proposer = OpenAICompatibleProposer(task, transport=httpx.MockTransport(handler))
    out = proposer.propose(repo, "Optimize runtime_loop", tmp_path / "ev-sr")
    assert target.read_text(encoding="utf-8") == "MAX_STEPS = 8\n"
    assert "<think>" not in out
    assert parse_proposal_metadata(out).hypothesis == "Double step window"


def test_apc_snapshot_prioritizes_explicit_files_over_large_sibling_dirs(
    tmp_path: Path,
) -> None:
    from evolith.xengine.proposer import _collect_apc_aligned_context

    big_dir = tmp_path / "a_big_dir"
    big_dir.mkdir()
    for i in range(4):
        (big_dir / f"filler_{i}.cpp").write_text("// filler\n" * 6000, encoding="utf-8")
    primary = tmp_path / "z_primary.py"
    primary.write_text("PRIMARY_KEY = 42\n", encoding="utf-8")

    snap = _collect_apc_aligned_context(
        tmp_path, ("a_big_dir", "z_primary.py"), max_total_chars=80_000
    )
    assert "=== FILE: z_primary.py ===" in snap
    assert "PRIMARY_KEY = 42" in snap


def test_extract_unified_diff_concatenates_multiple_blocks_and_preserves_inner_fences() -> None:
    response = (
        "Updating two files:\n"
        "```diff\n"
        "diff --git a/crates/xe-scheduler/src/lib.rs b/crates/xe-scheduler/src/lib.rs\n"
        "--- a/crates/xe-scheduler/src/lib.rs\n"
        "+++ b/crates/xe-scheduler/src/lib.rs\n"
        "@@ -1,3 +1,5 @@\n"
        " /// Example:\n"
        "+/// ```rust\n"
        "+/// let x = 1;\n"
        " /// ```\n"
        " pub fn f() {}\n"
        "```\n"
        "And worker:\n"
        "```diff\n"
        "diff --git a/worker/xengine_worker/runtime_loop.py b/worker/xengine_worker/runtime_loop.py\n"
        "--- a/worker/xengine_worker/runtime_loop.py\n"
        "+++ b/worker/xengine_worker/runtime_loop.py\n"
        "@@ -1 +1 @@\n"
        "-X = 1\n"
        "+X = 2\n"
        "```\n"
    )
    extracted = extract_unified_diff(response).decode("utf-8")
    assert "diff --git a/crates/xe-scheduler/src/lib.rs" in extracted
    assert "/// ```" in extracted
    assert "diff --git a/worker/xengine_worker/runtime_loop.py" in extracted
    assert "+X = 2" in extracted


def test_gemini_proposer_includes_cuda_sources_and_applies_neon_diff(tmp_path: Path) -> None:
    repo = tmp_path / "candidate"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    cu_file = repo / "worker/xengine_worker/kernels_sm120/csrc/shm_ar.cu"
    cu_file.parent.mkdir(parents=True)
    cu_file.write_text("__global__ void k() {}\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    cu_file.write_text("__global__ void __launch_bounds__(256) k() {}\n", encoding="utf-8")
    diff_text = subprocess.run(
        ["git", "diff"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    subprocess.run(["git", "checkout", "--", "."], cwd=repo, check=True)

    seen_req: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_req["url"] = str(request.url)
        seen_req["api_key_hdr"] = request.headers.get("x-goog-api-key")
        seen_req["json"] = json.loads(request.content.decode("utf-8"))
        text = (
            f"```diff\n{diff_text}```\n"
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Add launch bounds", '
            '"niche_key": "(plane=l1_kernel,focus=cu_bounds)", "patch_summary": "Launch bounds"}\n'
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": text}]}}]},
        )

    task = make_task(tmp_path, proposer_backend="gemini", proposer_model="models/gemini-4-neon")
    assert isinstance(build_proposer(task), GeminiProposer)

    out = GeminiProposer(task, api_key="gem-key", transport=httpx.MockTransport(handler)).propose(
        repo, "Optimize shm_ar.cu", tmp_path / "ev-gemini"
    )
    assert "__launch_bounds__(256)" in cu_file.read_text(encoding="utf-8")
    assert (
        seen_req["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent"
    )
    assert seen_req["api_key_hdr"] == "gem-key"
    body = seen_req["json"]
    assert isinstance(body, dict)
    user_text = body["contents"][0]["parts"][0]["text"]
    assert "=== FILE: worker/xengine_worker/kernels_sm120/csrc/shm_ar.cu ===" in user_text
    assert parse_proposal_metadata(out).hypothesis == "Add launch bounds"


def test_gemini_proposer_supports_search_replace_and_filters_thought_parts(tmp_path: Path) -> None:
    repo = tmp_path / "candidate"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    py_file = repo / "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py"
    py_file.parent.mkdir(parents=True)
    py_file.write_text("def step():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    def handler(_request: httpx.Request) -> httpx.Response:
        visible = (
            "FILE: worker/xengine_worker/models/deepseek_v41_sm120_dspark.py\n"
            "<<<<<<< SEARCH\n"
            "def step():\n"
            "    return 1\n"
            "=======\n"
            "def step():\n"
            "    return 2\n"
            ">>>>>>> REPLACE\n"
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Fast step", '
            '"niche_key": "(plane=l1_kernel,focus=dspark)", "patch_summary": "Fast step"}\n'
        )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"thought": True, "text": "internal chain of thought..."},
                                {"text": visible},
                            ]
                        },
                    }
                ]
            },
        )

    task = make_task(tmp_path, proposer_backend="gemini", proposer_model="gemini-4-neon")
    out = GeminiProposer(task, api_key="gem-key", transport=httpx.MockTransport(handler)).propose(
        repo, "Optimize dspark", tmp_path / "ev-sr"
    )
    assert "return 2" in py_file.read_text(encoding="utf-8")
    assert "internal chain of thought" not in out


def test_apply_search_replace_multiple_blocks_under_single_file_header(tmp_path: Path) -> None:
    py_file = tmp_path / "worker/xengine_worker/models/deepseek_v41_sm120.py"
    py_file.parent.mkdir(parents=True)
    py_file.write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")

    response = (
        "FILE: worker/xengine_worker/models/deepseek_v41_sm120.py\n"
        "<<<<<<< SEARCH\nA = 1\n=======\nA = 10\n>>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\nC = 3\n=======\nC = 30\n>>>>>>> REPLACE\n"
    )
    count = apply_search_replace_blocks(tmp_path, response)
    assert count == 2
    assert py_file.read_text(encoding="utf-8") == "A = 10\nB = 2\nC = 30\n"


def test_agy_code_proposer_builds_safe_headless_cmd_and_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_agy = tmp_path / "agy"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path('agy_inv.json').write_text(json.dumps({'args': sys.argv[1:], 'cf': os.environ.get('CF_EMAIL_API_TOKEN'), 'ssh': os.environ.get('SSHPASS')}))\n"
        'print(\'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Agy opt", "niche_key": "(plane=l1_kernel)", "patch_summary": "ok"}\')\n',
        encoding="utf-8",
    )
    fake_agy.chmod(0o755)
    monkeypatch.setenv("CF_EMAIL_API_TOKEN", "do-not-leak")
    monkeypatch.setenv("SSHPASS", "do-not-leak")

    task = make_task(tmp_path, proposer_backend="agy")
    built = build_proposer(task)
    assert isinstance(built, AgyCodeProposer)

    cand_dir = tmp_path / "cand"
    cand_dir.mkdir()
    out = AgyCodeProposer(task, executable=str(fake_agy)).propose(
        cand_dir, "Optimize Qwen4", tmp_path / "ev-agy"
    )
    assert "Agy opt" in out
    inv = json.loads((cand_dir / "agy_inv.json").read_text(encoding="utf-8"))
    assert inv["args"][:4] == [
        "-p",
        "Optimize Qwen4",
        "--dangerously-skip-permissions",
        "--output-format",
    ]
    assert "--model" not in inv["args"]
    assert inv["cf"] is None and inv["ssh"] is None

    custom_task = make_task(tmp_path, proposer_backend="agy", proposer_model="gemini-4-neon")
    custom_cmd = AgyCodeProposer(custom_task, executable=str(fake_agy))._build_cmd("Prompt")
    assert "--model" in custom_cmd and "gemini-4-neon" in custom_cmd

    for target_sentinel in ("DeepSeek-V4.1-Flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1214"):
        t_1214 = make_task(tmp_path, proposer_backend="agy", proposer_model=target_sentinel)
        assert "--model" not in AgyCodeProposer(t_1214, executable=str(fake_agy))._build_cmd(
            "Prompt"
        )
        assert GeminiProposer(t_1214, api_key="gem-key").model == "gemini-4-neon"

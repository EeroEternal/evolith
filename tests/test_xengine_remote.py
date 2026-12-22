from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

import pytest

from evolith.xengine.remote import RemotePreflightError, XEngineRemoteRunner
from evolith.xengine.task import XEngineRSITask

Executor = Callable[..., subprocess.CompletedProcess[str]]


def make_task(tmp_path: Path, **overrides: object) -> XEngineRSITask:
    values: dict[str, object] = {
        "project_root": tmp_path,
        "source_repo": tmp_path / "source",
        "remote_host": "gpu-test-host",
    }
    values.update(overrides)
    return XEngineRSITask(**values)  # type: ignore[arg-type]


def successful_executor(calls: list[list[str]], idle_mib: int = 4) -> Executor:
    def execute(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        joined = " ".join(args)
        if "nvidia-smi" in joined:
            output = "\n".join(f"{index}, {idle_mib} MiB, 0 %" for index in range(8)) + "\n"
        elif "config.json" in joined:
            output = "deepseek_v41\n"
        else:
            output = ""
        return subprocess.CompletedProcess(args, 0, output, "")

    return execute


def test_preflight_accepts_eight_idle_gpus_with_driver_context_and_matching_model(
    tmp_path: Path,
) -> None:
    calls: list[list[str]] = []
    runner = XEngineRemoteRunner(make_task(tmp_path), executor=successful_executor(calls, idle_mib=8))

    runner.preflight()

    assert any("nvidia-smi" in " ".join(call) for call in calls)
    assert any("docker info" in " ".join(call) for call in calls)
    assert any("config.json" in " ".join(call) for call in calls)
    assert all(call[0] in ("ssh", "sshpass") for call in calls)
    assert all("sudo" not in call for call in calls)


def test_preflight_rejects_busy_gpu_before_docker(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def busy(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, "0, 120 MiB, 0 %\n", "")

    runner = XEngineRemoteRunner(make_task(tmp_path), executor=busy)
    with pytest.raises(RemotePreflightError, match="GPU 0"):
        runner.preflight()

    assert len(calls) == 1


def test_preflight_preserves_gpu_query_error(tmp_path: Path) -> None:
    def unavailable(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args, 255, "", "kex_exchange_identification: Connection closed by remote host"
        )

    runner = XEngineRemoteRunner(make_task(tmp_path), executor=unavailable)
    with pytest.raises(RemotePreflightError, match="kex_exchange_identification"):
        runner.preflight()


def test_preflight_reports_docker_permission_without_sudo(tmp_path: Path) -> None:
    def denied(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        if "nvidia-smi" in joined:
            output = "\n".join(f"{index}, 0 MiB, 0 %" for index in range(8)) + "\n"
            return subprocess.CompletedProcess(args, 0, output, "")
        return subprocess.CompletedProcess(args, 1, "", "permission denied docker.sock")

    runner = XEngineRemoteRunner(make_task(tmp_path), executor=denied)
    with pytest.raises(RemotePreflightError, match="Docker access"):
        runner.preflight()


def test_benchmark_script_uses_unique_container_names_compile_guard_and_trap(
    tmp_path: Path,
) -> None:
    task = make_task(tmp_path)
    runner = XEngineRemoteRunner(task)

    script_a = runner.benchmark_script(
        "evolith-rsi/runs/g0001/screen/src",
        "evolith-rsi/runs/g0001/screen/metrics.json",
        task.screen_tiers,
        1,
        None,
    )
    script_b = runner.benchmark_script(
        "evolith-rsi/runs/g0002/screen/src",
        "evolith-rsi/runs/g0002/screen/metrics.json",
        task.screen_tiers,
        1,
        None,
    )
    verify_script = runner.benchmark_script(
        "evolith-rsi/runs/g0001/verify/candidate",
        "evolith-rsi/runs/g0001/verify/candidate.json",
        task.verify_tiers,
        1,
        "evolith-rsi/runs/g0001/verify/parity.json",
    )

    assert "evolith-g0001-screen" in script_a
    assert "evolith-g0002-screen" in script_b
    assert script_a != script_b
    assert "if [ ! -x ./target/release/xengine ]; then" in verify_script
    assert "cargo test --release -p xe-shm -p xe-scheduler --lib" in verify_script
    assert "trap 'rm -rf " in verify_script
    assert f'--bench-tiers "{task.verify_tiers}"' in verify_script
    assert "--repeats 1" in verify_script
    assert f"--model-dir {task.model_dir}" in verify_script
    assert "NCCL_P2P_DISABLE=1" not in verify_script
    assert "--max-prefill-chunk 24 --verify-greedy-json docs/benchmarks/phase3_vllm_greedy_reference.json" in verify_script
    assert "sudo" not in verify_script


def test_remote_benchmark_error_cleans_up_orphan_container_and_preserves_output(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def failed(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        calls.append(joined)
        if "nvidia-smi" in joined:
            output = "\n".join(f"{index}, 0 MiB, 0 %" for index in range(8)) + "\n"
            return subprocess.CompletedProcess(args, 0, output, "")
        if "docker rm -f" in joined:
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, 2, "build output", "vllm: unrecognized arguments")

    runner = XEngineRemoteRunner(make_task(tmp_path), executor=failed)
    with pytest.raises(RuntimeError, match="vllm: unrecognized arguments"):
        runner._run_benchmark(
            "evolith-rsi/runs/g0009/screen/src",
            "metrics.json",
            "public:1:1:512:64",
            1,
            None,
        )

    assert any("docker rm -f evolith-g0009-screen-src-metrics" in c for c in calls)


def test_verify_reuses_completed_round_checkpoints(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir(parents=True)
    # Pre-populate round 0 and round 1 checkpoints + parity (simulating interrupted g0003)
    (evidence / "verify-parity.json").write_text("{}", encoding="utf-8")
    for repeat in (0, 1):
        round_order = ["candidate", "baseline"] if repeat % 2 == 0 else ["baseline", "candidate"]
        for role in ("candidate", "baseline"):
            (evidence / f"{role}-r{repeat}.json").write_text(
                json.dumps(
                    {
                        "repeat": repeat,
                        "round_order": round_order,
                        "tiers": [
                            {
                                "label": "in512_c16",
                                "repeat": repeat,
                                "output_throughput_tok_s": 800.0 + repeat,
                                "median_ttft_ms": 50.0,
                                "mean_tpot_ms": 18.0,
                                "p99_itl_ms": 22.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

    base_tar = tmp_path / "base.tar.gz"
    cand_tar = tmp_path / "cand.tar.gz"
    base_tar.write_bytes(b"base")
    cand_tar.write_bytes(b"cand")

    executed_benchmarks: list[str] = []

    def resume_executor(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, "\n".join(f"{i}, 0 MiB, 0 %" for i in range(8)) + "\n", ""
            )
        if args[0] == "scp" and args[-1].endswith(".json"):
            local_dest = Path(args[-1])
            local_dest.write_text(
                json.dumps(
                    {
                        "tiers": [
                            {
                                "label": "in512_c16",
                                "repeat": 0,
                                "output_throughput_tok_s": 810.0,
                                "median_ttft_ms": 50.0,
                                "mean_tpot_ms": 18.0,
                                "p99_itl_ms": 22.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(args, 0, "", "")
        if "docker run" in joined:
            executed_benchmarks.append(joined)
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = XEngineRemoteRunner(make_task(tmp_path, repeats=3), executor=resume_executor)
    cand_metrics, base_metrics, _ = runner.verify("g0003", base_tar, cand_tar, evidence)

    # Only round 2 (candidate-r2 + baseline-r2 = 2 docker runs) should execute; r0 and r1 were reused!
    assert len(executed_benchmarks) == 2
    assert len(json.loads(cand_metrics.read_text())["tiers"]) == 3
    assert len(json.loads(base_metrics.read_text())["tiers"]) == 3


def test_sshpass_never_embeds_password_in_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSHPASS", "secret-value")
    calls: list[list[str]] = []
    runner = XEngineRemoteRunner(make_task(tmp_path), executor=successful_executor(calls))

    runner.preflight()

    assert calls[0][:2] == ["sshpass", "-e"]
    assert all("secret-value" not in arg for call in calls for arg in call)


def test_screen_baseline_recomputes_when_cached_file_lacks_new_c32_tier(
    tmp_path: Path,
) -> None:
    task = make_task(tmp_path)
    stale_cache = task.baseline_cache_dir / f"{'a' * 16}-screen-metrics.json"
    stale_cache.parent.mkdir(parents=True)
    # Stale cache only has in512_c1, missing in512_c32
    stale_cache.write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c1",
                        "repeat": 0,
                        "output_throughput_tok_s": 90.0,
                        "median_ttft_ms": 150.0,
                        "mean_tpot_ms": 9.0,
                        "p99_itl_ms": 10.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    base_tar = tmp_path / "base.tar.gz"
    base_tar.write_bytes(b"tar")

    docker_runs = 0

    def executor(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        nonlocal docker_runs
        joined = " ".join(args)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, "\n".join(f"{i}, 0 MiB, 0 %" for i in range(8)) + "\n", ""
            )
        if "docker run" in joined:
            docker_runs += 1
        if args[0] == "scp" and args[-1].endswith("-screen-metrics.json"):
            Path(args[-1]).write_text(
                json.dumps(
                    {
                        "tiers": [
                            {
                                "label": "in512_c1",
                                "repeat": 0,
                                "output_throughput_tok_s": 91.0,
                                "median_ttft_ms": 150.0,
                                "mean_tpot_ms": 9.0,
                                "p99_itl_ms": 10.0,
                            },
                            {
                                "label": "in512_c32",
                                "repeat": 0,
                                "output_throughput_tok_s": 1150.0,
                                "median_ttft_ms": 400.0,
                                "mean_tpot_ms": 22.0,
                                "p99_itl_ms": 30.0,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = XEngineRemoteRunner(task, executor=executor)
    out = runner.screen_baseline("a" * 64, base_tar)
    assert docker_runs == 1
    # Second call reuses the complete 2-tier cache without hitting remote Docker
    runner.screen_baseline("a" * 64, base_tar)
    assert docker_runs == 1
    assert {r["label"] for r in json.loads(out.read_text())["tiers"]} == {"in512_c1", "in512_c32"}


def test_gpu_smoke_runs_fast_pytest_and_cleans_shm_on_failure(tmp_path: Path) -> None:
    task = make_task(tmp_path, enable_gpu_smoke=True)
    cand_tar = tmp_path / "cand.tar.gz"
    cand_tar.write_bytes(b"tar")

    calls: list[str] = []

    def failing_smoke(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        calls.append(joined)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, "\n".join(f"{i}, 0 MiB, 0 %" for i in range(8)) + "\n", ""
            )
        if "pytest -q" in joined:
            return subprocess.CompletedProcess(
                args, 1, "", "TypeError: where(): scalar out= unsupported"
            )
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = XEngineRemoteRunner(task, executor=failing_smoke)
    with pytest.raises(RuntimeError, match="Remote GPU smoke exited 1"):
        runner.gpu_smoke("g0007-smoke", cand_tar)

    assert any("/dev/shm/xengine*" in c for c in calls)
    assert any("--network=none" in c and "--shm-size=32g" in c for c in calls)


def test_remote_runner_rejects_empty_host_and_cleans_stage_on_failed_screen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVOLITH_XENGINE_HOST", raising=False)
    empty_task = XEngineRSITask(project_root=tmp_path, source_repo=tmp_path / "source")
    with pytest.raises(RemotePreflightError, match="remote_host is required"):
        XEngineRemoteRunner(empty_task).preflight()

    cand_tar = tmp_path / "cand.tar.gz"
    cand_tar.write_bytes(b"tar")
    calls: list[str] = []

    def fail_bench(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        calls.append(joined)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, "\n".join(f"{i}, 0 MiB, 0 %" for i in range(8)) + "\n", ""
            )
        if "docker run" in joined:
            return subprocess.CompletedProcess(args, 2, "", "cargo build failed" * 400)
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = XEngineRemoteRunner(make_task(tmp_path), executor=fail_bench)
    with pytest.raises(RuntimeError) as exc_info:
        runner.screen("g0009-fail", cand_tar, tmp_path / "ev")
    assert len(str(exc_info.value)) <= 4100
    assert any("rm -rf evolith-rsi/runs/g0009-fail/screen" in c for c in calls)


def test_cli_xengine_status_escapes_rich_markup_and_requires_host_without_propose_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from evolith.cli import app
    from evolith.xengine.archive import XEngineArchive

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EVOLITH_XENGINE_HOST", raising=False)
    cli_runner = CliRunner()

    no_host = cli_runner.invoke(app, ["xengine-evolve", "--source", str(tmp_path)])
    assert no_host.exit_code != 0
    assert "EVOLITH_XENGINE_HOST" in no_host.output

    db_dir = tmp_path / ".evolith/xengine-rsi"
    db_dir.mkdir(parents=True)
    with XEngineArchive(db_dir / "archive.sqlite3") as archive:
        archive.start_candidate(
            "g0001-markup",
            1,
            None,
            b"diff",
            "a" * 64,
            hypothesis="Crash on [/workspace] or [/] markup",
            patch_summary="list[int]",
            evidence_dir=str(tmp_path / "ev"),
        )
    ok = cli_runner.invoke(app, ["xengine-status"])
    assert ok.exit_code == 0
    assert "g0001-markup" in ok.output


def test_verify_alternates_ab_ba_round_order_and_records_method(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir(parents=True)
    base_tar = tmp_path / "base.tar.gz"
    cand_tar = tmp_path / "cand.tar.gz"
    base_tar.write_bytes(b"base")
    cand_tar.write_bytes(b"cand")

    executed_outputs: list[str] = []

    def abba_executor(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, "\n".join(f"{i}, 0 MiB, 0 %" for i in range(8)) + "\n", ""
            )
        if "docker run" in joined:
            for repeat in range(3):
                for role in ("candidate", "baseline"):
                    marker = f"{role}-r{repeat}.json"
                    if marker in joined:
                        executed_outputs.append(marker)
        if args[0] == "scp" and args[-1].endswith(".json"):
            local_dest = Path(args[-1])
            if local_dest.name == "verify-parity.json":
                local_dest.write_text("{}", encoding="utf-8")
            else:
                local_dest.write_text(
                    json.dumps(
                        {
                            "tiers": [
                                {
                                    "label": "in512_c16",
                                    "repeat": 0,
                                    "output_throughput_tok_s": 800.0,
                                    "median_ttft_ms": 50.0,
                                    "mean_tpot_ms": 18.0,
                                    "p99_itl_ms": 22.0,
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = XEngineRemoteRunner(make_task(tmp_path, repeats=3), executor=abba_executor)
    runner.verify("g0010", base_tar, cand_tar, evidence)

    assert executed_outputs == [
        "candidate-r0.json",
        "baseline-r0.json",
        "baseline-r1.json",
        "candidate-r1.json",
        "candidate-r2.json",
        "baseline-r2.json",
    ]
    method = json.loads((evidence / "verification-method.json").read_text(encoding="utf-8"))
    assert method["round_major_interleaved"] is True
    assert method["alternating_ab_ba"] is True
    assert method["balanced_ab_ba"] is False
    assert method["candidate_first_rounds"] == 2
    assert method["baseline_first_rounds"] == 1
    assert method["repeats"] == 3
    assert method["round_orders"] == [
        ["candidate", "baseline"],
        ["baseline", "candidate"],
        ["candidate", "baseline"],
    ]

    # Even repeats (e.g. 4) achieves exact AB/BA balance
    ev4 = tmp_path / "evidence-4"
    ev4.mkdir(parents=True)
    runner4 = XEngineRemoteRunner(make_task(tmp_path, repeats=4), executor=abba_executor)
    runner4.verify("g0011", base_tar, cand_tar, ev4)
    method4 = json.loads((ev4 / "verification-method.json").read_text(encoding="utf-8"))
    assert method4["alternating_ab_ba"] is True
    assert method4["balanced_ab_ba"] is True
    assert method4["candidate_first_rounds"] == 2
    assert method4["baseline_first_rounds"] == 2


def test_verify_invalidates_stale_order_checkpoints(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence-stale"
    evidence.mkdir(parents=True)
    (evidence / "verify-parity.json").write_text("{}", encoding="utf-8")

    # Round 0 matches new order ["candidate", "baseline"] -> should be reused
    for role in ("candidate", "baseline"):
        (evidence / f"{role}-r0.json").write_text(
            json.dumps(
                {
                    "repeat": 0,
                    "round_order": ["candidate", "baseline"],
                    "tiers": [
                        {
                            "label": "in512_c16",
                            "repeat": 0,
                            "output_throughput_tok_s": 800.0,
                            "median_ttft_ms": 50.0,
                            "mean_tpot_ms": 18.0,
                            "p99_itl_ms": 22.0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    # Round 1 has legacy/mismatched order (missing round_order on baseline, old order on candidate)
    (evidence / "candidate-r1.json").write_text(
        json.dumps(
            {
                "repeat": 1,
                "round_order": ["candidate", "baseline"],
                "tiers": [
                    {
                        "label": "in512_c16",
                        "repeat": 1,
                        "output_throughput_tok_s": 800.0,
                        "median_ttft_ms": 50.0,
                        "mean_tpot_ms": 18.0,
                        "p99_itl_ms": 22.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (evidence / "baseline-r1.json").write_text(
        json.dumps(
            {
                "tiers": [
                    {
                        "label": "in512_c16",
                        "repeat": 1,
                        "output_throughput_tok_s": 800.0,
                        "median_ttft_ms": 50.0,
                        "mean_tpot_ms": 18.0,
                        "p99_itl_ms": 22.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    base_tar = tmp_path / "base.tar.gz"
    cand_tar = tmp_path / "cand.tar.gz"
    base_tar.write_bytes(b"base")
    cand_tar.write_bytes(b"cand")

    executed_outputs: list[str] = []

    def executor(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        joined = " ".join(args)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, "\n".join(f"{i}, 0 MiB, 0 %" for i in range(8)) + "\n", ""
            )
        if "docker run" in joined:
            for repeat in range(2):
                for role in ("candidate", "baseline"):
                    marker = f"{role}-r{repeat}.json"
                    if marker in joined:
                        executed_outputs.append(marker)
        if args[0] == "scp" and args[-1].endswith(".json"):
            Path(args[-1]).write_text(
                json.dumps(
                    {
                        "tiers": [
                            {
                                "label": "in512_c16",
                                "repeat": 0,
                                "output_throughput_tok_s": 810.0,
                                "median_ttft_ms": 50.0,
                                "mean_tpot_ms": 18.0,
                                "p99_itl_ms": 22.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(args, 0, "", "")

    runner = XEngineRemoteRunner(make_task(tmp_path, repeats=2), executor=executor)
    runner.verify("g0012", base_tar, cand_tar, evidence)

    # Round 0 was reused; stale Round 1 checkpoints were invalidated and re-run in BA order!
    assert executed_outputs == ["baseline-r1.json", "candidate-r1.json"]
    r1_cand = json.loads((evidence / "candidate-r1.json").read_text(encoding="utf-8"))
    assert r1_cand["round_order"] == ["baseline", "candidate"]


def _sample_ppu_smi_output(used_by_idx: dict[int, int]) -> str:
    lines = ["+-------------------------------+"]
    for idx, mib in sorted(used_by_idx.items()):
        lines.append(f"| {idx}  PPU-ZW810E        N/A        | 00000000:A{idx}:00.0     | 0 |")
        lines.append(f"| N/A  31C   N/A       84W / 400W | {mib}MiB / 98304MiB      | 0% Default |")
    return "\n".join(lines) + "\n"


def test_ppu_zw810e_preflight_uses_ppu_smi_and_rejects_busy_ppu(tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def idle_exec(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        joined = " ".join(args)
        if "ppu-smi" in joined:
            return subprocess.CompletedProcess(
                args, 0, _sample_ppu_smi_output({i: 3 for i in range(16)}), ""
            )
        if "config.json" in joined:
            return subprocess.CompletedProcess(args, 0, "deepseek_v41\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    task = make_task(
        tmp_path,
        hardware_profile="ppu-8xzw810e-tp8",
        gpu_devices="8,9,10,11,12,13,14,15",
    )
    XEngineRemoteRunner(task, executor=idle_exec).preflight()
    assert any("ppu-smi" in " ".join(c) for c in calls)
    assert all("nvidia-smi" not in " ".join(c) for c in calls)

    def busy_exec(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args,
            0,
            _sample_ppu_smi_output({i: (84000 if i == 10 else 3) for i in range(16)}),
            "",
        )

    with pytest.raises(RemotePreflightError, match="GPU 10 is occupied"):
        XEngineRemoteRunner(task, executor=busy_exec).preflight()


def test_ppu_zw810e_benchmark_script_uses_alixpu_devices_and_sail_env(tmp_path: Path) -> None:
    task = make_task(
        tmp_path,
        hardware_profile="ppu-8xzw810e-tp8",
        gpu_devices="8,9,10,11,12,13,14,15",
    )
    script = XEngineRemoteRunner(task).benchmark_script(
        "evolith-rsi/runs/g0001/screen/src",
        "evolith-rsi/runs/g0001/screen/metrics.json",
        task.screen_tiers,
        1,
        None,
    )
    assert "--device=/dev/alixpu " in script
    assert "--device=/dev/alixpu_ctl " in script
    assert "--device=/dev/alixpu_ppu8" in script
    assert "--device=/dev/alixpu_ppu15" in script
    assert "--gpus " not in script
    assert "XENGINE_BACKEND=sail" in script
    assert "/usr/local/bin/python3" in script
    assert "bash -lc" in script
    assert "--entrypoint bash" not in script
    assert "command -v cargo" in script


@pytest.mark.parametrize("allocation", [
    "NVIDIA_VISIBLE_DEVICES=all",
    'requests=[{"DeviceIDs":null,"Count":-1}]',
    'requests=[{"DeviceIDs":["6"]}]',
])
def test_preflight_checks_container_reservation_even_on_idle_cards(
    tmp_path: Path, allocation: str,
) -> None:
    calls: list[list[str]] = []
    idle = successful_executor(calls)

    def reserved(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "DeviceRequests" in " ".join(args):
            return subprocess.CompletedProcess(args, 0, allocation, "")
        return idle(args, **kwargs)

    with pytest.raises(RemotePreflightError, match="Requested GPUs"):
        XEngineRemoteRunner(make_task(tmp_path), executor=reserved).preflight()
    assert not any("docker run" in " ".join(call) for call in calls)


def test_fa4_remote_uses_fresh_readonly_stage(tmp_path: Path) -> None:
    calls = []
    stage = "/tmp/evolith-fa4.ABCD987654"
    runner = successful_executor(calls)

    def execute(args, **kwargs):
        result = runner(args, **kwargs)
        if "mktemp -d" in args[-1]:
            result.stdout = stage + "\n"
        elif "/probe/fa4_probe.py" in args[-1]:
            result.stdout = 'EVOLITH_FA4 {"tag": "run"}\n'
        return result

    remote = XEngineRemoteRunner(make_task(tmp_path, gpu_devices="2"), executor=execute)
    with pytest.raises(RemotePreflightError, match="image"):
        remote.run_fa4_probe(tmp_path / "candidate.tar.gz", {"image": "other"})
    assert remote.run_fa4_probe(tmp_path / "candidate.tar.gz", {"image": remote.task.image}) == {
        "tag": "run"
    }
    script = next(call[-1] for call in calls if "/probe/fa4_probe.py" in call[-1])
    assert "--network none" in script and "--pull=never" in script
    assert "--gpus device=2" in script and f"{stage}:/probe:ro" in script
    assert "--cap-drop ALL" in script and "-I -B" in script
    assert calls[-1][-1].endswith(stage) and "rm -rf --" in calls[-1][-1]


def test_fa4_probe_checks_archive_and_wheel_before_import(tmp_path: Path) -> None:
    import hashlib
    import tarfile
    from zipfile import ZipFile

    from evolith.xengine.evokernels import PIN
    from evolith.xengine.fa4_probe import unpack_worker

    wheel = tmp_path / "worker/third_party/evokernels-0.2.0-py3-none-any.whl"
    wheel.parent.mkdir(parents=True)
    with ZipFile(wheel, "w") as bundle:
        bundle.writestr("evokernels-0.2.0.dist-info/METADATA", "Name: evokernels\nVersion: 0.2.0\n")
        bundle.writestr("evokernels-0.2.0.dist-info/RECORD", "")
        bundle.writestr("evokernels/sm120/kernel.py", "def forward(): pass")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    archive = tmp_path / "candidate.tar.gz"
    for pin in ("0" * 64, digest):
        (tmp_path / PIN).write_text(f"{pin}  {wheel.name}\n")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(tmp_path / "worker", arcname="worker")
        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
        root = tmp_path / pin
        with pytest.raises(ValueError, match="archive digest"):
            unpack_worker(archive, "0" * 64, root)
        if pin != digest:
            with pytest.raises(ValueError, match="wheel digest"):
                unpack_worker(archive, sha, root)
        else:
            unpack_worker(archive, sha, root)
            assert (root / "wheel/evokernels/sm120/kernel.py").is_file()


@pytest.mark.parametrize("command", ["xengine-evolve", "xengine-submit", "xengine-resume"])
def test_fa4_execution_cli_rejects_invalid_spec(tmp_path, command):
    from typer.testing import CliRunner

    from evolith.cli import app

    spec = tmp_path / "invalid.json"
    spec.write_text('{"entrypoint":"installed.attention:forward","keys":129}')
    args = [command, "--fa4-execution", str(spec)]
    if command == "xengine-submit":
        args.extend(["--patch", str(spec), "--hypothesis", "FA4"])
    elif command == "xengine-resume":
        args.append("test")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2
    assert "entrypoint" in result.output


@pytest.mark.parametrize("sample", ["0 MiB, 100 %", "0 MiB, N/A", "0 MiB", "0 MiB, 1 %"])
def test_gpu_activity_or_unknown_utilization_blocks_launch(tmp_path: Path, sample: str) -> None:
    def execute(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "index,memory.used,utilization.gpu" in " ".join(args)
        return subprocess.CompletedProcess(args, 0, f"0, {sample}", "")

    runner = XEngineRemoteRunner(make_task(tmp_path, gpu_devices="0"), executor=execute)
    with pytest.raises(RemotePreflightError, match="GPU 0"):
        runner.preflight()


@pytest.mark.parametrize("version", ["3.12", "3.14", "invalid"])
def test_overlay_mounts_follow_image_python(tmp_path: Path, version: str) -> None:
    runner = XEngineRemoteRunner(make_task(tmp_path, hardware_profile="sm120-1x5090-tp1"))
    script = tmp_path / "scripts" / "prepare_sm120_overlay.sh"
    script.parent.mkdir()
    script.write_text(
        "#!/bin/bash\necho '-v /fi:/usr/local/lib/python3.12/dist-packages/flashinfer/jit:ro "
        "-v /lib:/usr/local/lib/python3.12/dist-packages/b12x:ro -e FLAG=1'\n"
    )
    script.chmod(0o755)
    packages = f"/usr/local/lib/python{version}/dist-packages"
    shell = (
        f"set -eu\ndocker() {{ echo {packages}; }}\n"
        + runner._overlay_env_snippet("/tmp/overlay")
        + '\nprintf "%s\\n" "${DOCKER_OVERLAY_ARGS[@]}"'
    )
    result = subprocess.run(["bash", "-c", shell], cwd=tmp_path, capture_output=True, text=True)
    if version == "invalid":
        assert result.returncode != 0
        assert "Invalid FlashInfer" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "-v", f"/fi:{packages}/flashinfer/jit:ro", "-v", f"/lib:{packages}/b12x:ro", "-e", "FLAG=1",
        ]


def test_benchmark_revision_follows_frozen_archive_after_checkout_moves(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    repo = task.upstream_dir
    repo.mkdir(parents=True)

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
            cwd=repo, text=True,
        ).strip()

    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "frozen")
    archived = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-qm", "advanced")
    runner = XEngineRemoteRunner(task)
    runner.pin_upstream(archived[:7])
    script = runner.benchmark_script("/src", "/metrics.json", "tier", 1, None)
    assert f"XENGINE_GIT_SHA={archived} " in script
    assert git("rev-parse", "HEAD") not in script
    with pytest.raises(ValueError):
        runner.pin_upstream("HEAD")


@pytest.mark.parametrize(
    ("repeat", "fault", "interrupt"),
    [
        (1, "missing_first", False),
        (1, "missing_second", False),
        (0, "missing_first", False),
        (0, "missing_parity", False),
        (1, "wrong_order", False),
        (0, "malformed", False),
        (1, "missing_first", True),
        (1, "stale_aggregate", False),
    ],
)
def test_partial_resume_replays_whole_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repeat: int, fault: str, interrupt: bool,
) -> None:
    evidence = tmp_path / "receipts"
    evidence.mkdir()
    runner = XEngineRemoteRunner(make_task(tmp_path, repeats=2), executor=successful_executor([]))
    calls: list[str] = []
    orders = [["candidate", "baseline"], ["baseline", "candidate"]]
    first, second = [f"{role}-r{repeat}.json" for role in orders[repeat]]
    interrupted = False

    def benchmark(source: str, output: str, *args: object) -> None:
        nonlocal interrupted
        calls.append(Path(output).name)
        if interrupt and not interrupted and calls[-1] == second:
            interrupted = True
            raise RuntimeError("interrupted pair")

    def download(source: str, path: Path) -> Path:
        if path.name == "verify-parity.json":
            path.write_text('{"triton_recompilations": 0}')
        else:
            path.write_text(json.dumps({"tiers": [{
                "label": "in512_c16", "repeat": 0, "output_throughput_tok_s": 810.0,
                "median_ttft_ms": 50.0, "mean_tpot_ms": 18.0, "p99_itl_ms": 22.0,
            }]}))
        return path

    monkeypatch.setattr(runner, "_run_benchmark", benchmark)
    monkeypatch.setattr(runner, "_download", download)
    monkeypatch.setattr(runner, "_upload_and_extract", lambda archive, stage, role: role)
    for i, order in enumerate(orders):
        for role in order:
            path = download("", evidence / f"{role}-r{i}.json")
            raw = json.loads(path.read_bytes())
            raw["tiers"][0]["output_throughput_tok_s"] = 700.0
            path.write_text(json.dumps(dict(raw, repeat=i, round_order=order)))
    parity = download("", evidence / "verify-parity.json")
    if fault == "stale_aggregate":
        runner.verify("paired", tmp_path, tmp_path, evidence)
        assert not calls
    if fault == "missing_parity":
        parity.unlink()
    elif fault == "malformed":
        (evidence / second).write_text("{")
    elif fault == "wrong_order":
        path = evidence / first
        raw = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(raw, round_order=orders[1 - repeat])))
    else:
        (evidence / (second if fault == "missing_second" else first)).unlink()
    if interrupt:
        with pytest.raises(RuntimeError, match="interrupted pair"):
            runner.verify("paired", tmp_path, tmp_path, evidence)
        calls.clear()
    candidate, baseline, _ = runner.verify("paired", tmp_path, tmp_path, evidence)
    assert calls == [first, second]
    for path in (candidate, baseline):
        rows = json.loads(path.read_bytes())["tiers"]
        assert rows[repeat]["output_throughput_tok_s"] == 810.0
        assert rows[1 - repeat]["output_throughput_tok_s"] == 700.0
    assert json.loads((evidence / "verification-method.json").read_bytes())["round_orders"] == orders

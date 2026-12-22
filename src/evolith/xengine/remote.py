from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Callable

from evolith.core.cuda_slot import build_remote_flock_slot_snippet
from evolith.xengine.gates import check_benchmark_provenance
from evolith.xengine.task import (
    TierMetric,
    XEngineRSITask,
    matches_verification_round,
    verification_round_order,
)

Executor = Callable[..., subprocess.CompletedProcess[str]]


def _install_evokernels(python: str) -> str:
    verifier = Path(__file__).with_name("wheel_pin.py").read_text()
    return (
        f'wheel=$({python} -I -c {shlex.quote(verifier)})\n'
        'if [ -n "$wheel" ]; then\n'
        f"  {python} -m pip install --disable-pip-version-check --no-index --no-deps "
        '--force-reinstall "$wheel"\n'
        "fi\n"
    )


class RemotePreflightError(RuntimeError):
    pass


class RemoteInfraError(RuntimeError):
    """Transient SSH/SCP transport, timeout, or remote stage lock error (0 premise strikes)."""


def _sanitize_container_token(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip("-")
    return cleaned[:48] or "run"


class XEngineRemoteRunner:
    def __init__(self, task: XEngineRSITask, executor: Executor | None = None) -> None:
        self.task = task
        self.executor = executor or self._execute
        self.destination = f"{task.remote_user}@{task.remote_host}"
        self._use_sudo_docker: bool = False
        self._upstream_sha = ""

    def pin_upstream(self, revision: str) -> None:
        """Expand the archived short SHA for XEngine's full-length parity reporter."""
        if not re.fullmatch(r"[0-9a-fA-F]{7,40}", revision):
            raise ValueError("Missing or invalid archived upstream SHA")
        self._upstream_sha = revision.lower()

    @staticmethod
    def _execute(
        args: list[str], *, cwd: Path | None = None, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=timeout)

    def _require_host(self) -> None:
        if not self.task.remote_host.strip():
            raise RemotePreflightError(
                "remote_host is required for remote execution; pass --host or set EVOLITH_XENGINE_HOST"
            )

    def _ssh_multiplex_opts(self) -> list[str]:
        if self.executor != self._execute:
            return []
        from evolith.core.remote_exec import build_ssh_multiplex_opts

        return build_ssh_multiplex_opts("/tmp/evolith-ssh-%C", persist_seconds=300)

    @staticmethod
    def _is_pre_auth_ssh_drop(res: subprocess.CompletedProcess[str]) -> bool:
        from evolith.core.remote_exec import is_transient_ssh_drop

        return is_transient_ssh_drop(res.returncode, res.stderr + res.stdout)

    def _ssh(self, args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess[str]:
        self._require_host()
        command = ["sshpass", "-e", "ssh"] if os.environ.get("SSHPASS") else ["ssh"]
        command.extend(
            [
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=6",
                *self._ssh_multiplex_opts(),
            ]
        )
        if not os.environ.get("SSHPASS"):
            command.extend(["-o", "BatchMode=yes"])
        command.extend([self.destination, shlex.join(args)])
        max_tries = 3 if self.executor == self._execute else 1
        last_res: subprocess.CompletedProcess[str] | None = None
        for attempt in range(max_tries):
            try:
                last_res = self.executor(
                    command, timeout=timeout or self.task.remote_timeout_sec
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise RemoteInfraError(f"SSH transport failed: {exc}") from exc
            if not self._is_pre_auth_ssh_drop(last_res) or attempt + 1 >= max_tries:
                return last_res
            time.sleep(3.0 * (attempt + 1))
        assert last_res is not None
        return last_res

    def _scp(self, source: str, destination: str) -> subprocess.CompletedProcess[str]:
        self._require_host()
        command = ["sshpass", "-e", "scp"] if os.environ.get("SSHPASS") else ["scp"]
        command.extend(
            [
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=15",
                "-o",
                "ServerAliveInterval=15",
                "-o",
                "ServerAliveCountMax=6",
                *self._ssh_multiplex_opts(),
            ]
        )
        if not os.environ.get("SSHPASS"):
            command.extend(["-o", "BatchMode=yes"])
        command.extend([source, destination])
        max_tries = 3 if self.executor == self._execute else 1
        last_res: subprocess.CompletedProcess[str] | None = None
        for attempt in range(max_tries):
            try:
                last_res = self.executor(command, timeout=self.task.remote_timeout_sec)
            except (subprocess.TimeoutExpired, OSError) as exc:
                if attempt + 1 >= max_tries:
                    raise RemoteInfraError(f"SCP transfer failed: {exc}") from exc
                time.sleep(1.5 * (attempt + 1))
                continue
            if last_res.returncode == 0 or attempt + 1 >= max_tries:
                return last_res
            time.sleep(1.5 * (attempt + 1))
        assert last_res is not None
        return last_res

    @staticmethod
    def _require_success(result: subprocess.CompletedProcess[str], action: str) -> str:
        if result.returncode:
            detail = (result.stderr + result.stdout).strip()
            raise RemoteInfraError(f"{action} exited {result.returncode}: {detail}")
        return result.stdout

    def _docker_backend(self) -> str:
        return self.task.resolved_hardware_profile().canonical_accelerator_spec().docker_backend

    def _is_ppu(self) -> bool:
        return self._docker_backend() == "sail"

    def _is_ascend(self) -> bool:
        return self._docker_backend() == "ascend"

    def _expected_gpu_ids(self) -> list[str]:
        raw = self.task.gpu_devices.strip()
        hw = self.task.resolved_hardware_profile()
        if raw == "0,1,2,3,4,5,6,7" and hw.world_size != 8:
            return [str(i) for i in range(hw.world_size)]
        ids = [tok.strip() for tok in raw.split(",") if tok.strip()]
        return ids or [str(i) for i in range(hw.world_size)]

    def _sudo_shell_prefix(self) -> str:
        if not self._use_sudo_docker:
            return ""
        pw = os.environ.get("SSHPASS", "")
        if pw:
            return f"printf '%s\\n' {shlex.quote(pw)} | sudo -S -p '' "
        return "sudo -n "

    def _rustup_env_snippet(self) -> str:
        rustup_prefix = shlex.quote(self.task.remote_rustup_root.strip())
        return f"""CUSTOM_RUSTUP_ROOT={rustup_prefix}
if [ -z "$CUSTOM_RUSTUP_ROOT" ] && [ -n "${{EVOLITH_XENGINE_RUSTUP_ROOT:-}}" ]; then
  CUSTOM_RUSTUP_ROOT="$EVOLITH_XENGINE_RUSTUP_ROOT"
elif [ -z "$CUSTOM_RUSTUP_ROOT" ] && [ -d "$HOME/evolith-rsi/rustup/cargo/bin" ]; then
  CUSTOM_RUSTUP_ROOT="$HOME/evolith-rsi/rustup"
elif [ -z "$CUSTOM_RUSTUP_ROOT" ] && [ -d "/data02/xengine-work/rustup/cargo/bin" ]; then
  CUSTOM_RUSTUP_ROOT="/data02/xengine-work/rustup"
fi
if [ -n "$CUSTOM_RUSTUP_ROOT" ] && [ -d "$CUSTOM_RUSTUP_ROOT/cargo/bin" ]; then
  export CARGO_HOME="${{CARGO_HOME:-$CUSTOM_RUSTUP_ROOT/cargo}}"
  export RUSTUP_HOME="${{RUSTUP_HOME:-$CUSTOM_RUSTUP_ROOT/rustup}}"
  export PATH="$CUSTOM_RUSTUP_ROOT/cargo/bin:$HOME/.cargo/bin:$PATH"
else
  export PATH="$HOME/.cargo/bin:$PATH"
fi"""

    def _overlay_env_snippet(self, overlay_dir: str) -> str:
        hw = self.task.resolved_hardware_profile()
        if not hw.overlay_script:
            return "DOCKER_OVERLAY_ARGS=()"
        ov_script = shlex.quote(f"./{hw.overlay_script.lstrip('./')}")
        q_ov_dir = shlex.quote(overlay_dir)
        probe = (
            "import importlib.util,pathlib; "
            "print(pathlib.Path(importlib.util.find_spec('flashinfer').origin).parent.parent)"
        )
        return f"""DOCKER_OVERLAY_ARGS=()
if [ -x {ov_script} ]; then
  overlay_flags=$({ov_script} --print-docker-args {q_ov_dir})
  read -r -a DOCKER_OVERLAY_ARGS <<< "$overlay_flags"
  packages=$({self._sudo_shell_prefix()}docker run --rm --network=none --pull=never --entrypoint /usr/bin/python3 {shlex.quote(self.task.image)} -c {shlex.quote(probe)})
  if [[ ! "$packages" =~ ^/usr/local/lib/python3[.][0-9]+/(dist|site)-packages$ ]]; then
    echo "Invalid FlashInfer package directory" >&2
    exit 1
  fi
  for i in "${{!DOCKER_OVERLAY_ARGS[@]}}"; do
    arg=${{DOCKER_OVERLAY_ARGS[i]}}
    if [[ "$arg" =~ ^([^:]+):/usr/local/lib/python3[.][0-9]+/(dist|site)-packages/(.+):ro$ ]]; then
      DOCKER_OVERLAY_ARGS[i]="${{BASH_REMATCH[1]}}:$packages/${{BASH_REMATCH[3]}}:ro"
    fi
  done
fi"""

    @staticmethod
    def _parse_ppu_smi_memory_mib(output: str) -> dict[str, int]:
        mem_by_idx: dict[str, int] = {}
        cur_idx: str | None = None
        for line in output.splitlines():
            m_dev = re.match(r"^\|\s*(\d+)\s+PPU-", line)
            if m_dev:
                cur_idx = m_dev.group(1)
                continue
            if cur_idx is not None:
                m_mem = re.search(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", line)
                if m_mem:
                    mem_by_idx[cur_idx] = int(m_mem.group(1))
                    cur_idx = None
        return mem_by_idx

    @staticmethod
    def _parse_npu_smi_info(output: str) -> tuple[dict[str, int], dict[str, int]]:
        """Parse `npu-smi info` into `(total_hbm_mib_by_die, process_mem_mib_by_die)`.

        Handles both single-die and Atlas A3 dual-die (`card, chip`) tables: idle Ascend
        dies keep ~3 GiB firmware HBM resident, so occupancy is determined from active
        processes in the bottom process table rather than raw HBM usage.
        """
        card_chips: list[tuple[int, int, int]] = []
        proc_rows: list[tuple[int, int, int]] = []
        in_proc_table = False
        pending_single_npu_id: int | None = None
        for line in output.splitlines():
            if "Process id" in line and "Process name" in line:
                in_proc_table = True
                continue
            if not in_proc_table:
                m_hdr_950 = re.match(r"^\|\s*(\d+)\s*\|\s*(?:Ascend)?950\S*\s*\|", line)
                if m_hdr_950:
                    pending_single_npu_id = int(m_hdr_950.group(1))
                    continue
                m_chip = re.match(r"^\|\s*(\d+)\s+(\d+)\s+\|", line)
                m_chip_950 = re.match(
                    r"^\|\s*\|\s*\|\s*[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d+\s*\|",
                    line,
                )
                m_hbm = re.search(r"(\d+)\s*/\s*(\d+)\s*\|$", line)
                if m_chip and m_hbm:
                    card_chips.append(
                        (int(m_chip.group(1)), int(m_chip.group(2)), int(m_hbm.group(2)))
                    )
                    pending_single_npu_id = None
                elif m_chip_950 and m_hbm and pending_single_npu_id is not None:
                    card_chips.append((pending_single_npu_id, 0, int(m_hbm.group(2))))
                    pending_single_npu_id = None
            else:
                if "No running processes found" in line:
                    continue
                m_proc = re.match(
                    r"^\|\s*(\d+)\s+(\d+)\s+\|\s*(\d+)\s+\|\s*\S+\s+\|\s*(\d+)\s*\|",
                    line,
                )
                if m_proc:
                    proc_rows.append(
                        (int(m_proc.group(1)), int(m_proc.group(2)), int(m_proc.group(4)))
                    )
                    continue
                m_proc_950 = re.match(
                    r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\S+\s*\|\s*(\d+)\s*\|",
                    line,
                )
                if m_proc_950:
                    proc_rows.append(
                        (int(m_proc_950.group(1)), 0, int(m_proc_950.group(3)))
                    )

        total_by_die: dict[str, int] = {}
        pair_to_die: dict[tuple[int, int], str] = {}
        for logical_idx, (card, chip, total_mib) in enumerate(card_chips):
            die_key = str(logical_idx)
            total_by_die[die_key] = total_mib
            pair_to_die[(card, chip)] = die_key

        chips_per_card = max((chip for _, chip, _ in card_chips), default=0) + 1
        proc_mem_by_die: dict[str, int] = {k: 0 for k in total_by_die}
        for card, chip, proc_mib in proc_rows:
            die_key = pair_to_die.get((card, chip), str(card * chips_per_card + chip))
            proc_mem_by_die[die_key] = proc_mem_by_die.get(die_key, 0) + max(proc_mib, 1)
        return total_by_die, proc_mem_by_die

    def _check_gpus(self) -> None:
        if self._is_ascend():
            result = self._ssh(["npu-smi", "info"])
            if result.returncode:
                detail = (result.stderr + result.stdout).strip()
                raise RemotePreflightError(f"Unable to inspect remote Ascend NPUs: {detail}")
            total_by_die, proc_mem_by_die = self._parse_npu_smi_info(result.stdout)
            wanted = self._expected_gpu_ids()
            seen_wanted = 0
            for idx in wanted:
                if idx not in total_by_die:
                    continue
                seen_wanted += 1
                proc_mib = proc_mem_by_die.get(idx, 0)
                if proc_mib > self.task.max_gpu_idle_mib:
                    raise RemotePreflightError(
                        f"NPU die {idx} is occupied by active process ({proc_mib} MiB)"
                    )
            if len(total_by_die) < len(wanted) or seen_wanted != len(wanted):
                raise RemotePreflightError(
                    f"Expected {len(wanted)} NPU dies, found {len(total_by_die)}"
                )
            return
        if self._is_ppu():
            result = self._ssh(["ppu-smi"])
            if result.returncode:
                detail = (result.stderr + result.stdout).strip()
                raise RemotePreflightError(f"Unable to inspect remote PPUs: {detail}")
            mem_by_idx = self._parse_ppu_smi_memory_mib(result.stdout)
            wanted = self._expected_gpu_ids()
            seen_wanted = 0
            for idx in wanted:
                if idx not in mem_by_idx:
                    continue
                seen_wanted += 1
                used_mib = mem_by_idx[idx]
                if used_mib > self.task.max_gpu_idle_mib:
                    raise RemotePreflightError(f"GPU {idx} is occupied: {used_mib} MiB")
            if len(mem_by_idx) < len(wanted) or seen_wanted != len(wanted):
                raise RemotePreflightError(
                    f"Expected {len(wanted)} GPUs, found {len(mem_by_idx)}"
                )
            return
        result = self._ssh(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ]
        )
        if result.returncode:
            detail = (result.stderr + result.stdout).strip()
            raise RemotePreflightError(f"Unable to inspect remote GPUs: {detail}")
        rows = [line for line in result.stdout.splitlines() if line.strip()]
        wanted = self._expected_gpu_ids()
        wanted_set = set(wanted)
        seen: set[str] = set()
        for row in rows:
            index, _, telemetry = row.partition(",")
            index = index.strip()
            if index not in wanted_set:
                continue
            match = re.fullmatch(r" *([0-9]+) MiB, *([0-9]+) *%", telemetry)
            if match is None or index in seen:
                raise RemotePreflightError(f"Invalid GPU {index} telemetry: {row}")
            seen.add(index)
            memory_mib, utilization = map(int, match.groups())
            if memory_mib > self.task.max_gpu_idle_mib or utilization != 0:
                raise RemotePreflightError(f"GPU {index} is occupied: {telemetry.strip()}")
        if seen != wanted_set or len(seen) != len(wanted):
            raise RemotePreflightError(f"Expected {len(wanted)} GPUs, found {len(seen)}")

    def probe_hardware(self, *, prefer_pp2_on_dual_socket_pcie: bool = True):
        """Auto-probe remote accelerator architecture, VRAM/HBM, and interconnect topology."""
        from evolith.xengine.hardware import (
            infer_ascend_hardware_profile_from_probe,
            infer_hardware_profile_from_probe,
        )

        if self._is_ascend():
            smi = self._ssh(["npu-smi", "info"], timeout=30)
            if smi.returncode:
                raise RemotePreflightError(
                    f"Failed to query Ascend NPU capabilities on {self.destination}: "
                    f"{(smi.stderr + smi.stdout).strip()}"
                )
            hw = self.task.resolved_hardware_profile()
            default_dp = 1 if "950" in smi.stdout else 2
            profile = infer_ascend_hardware_profile_from_probe(
                smi.stdout,
                dp_size=hw.dp_size if hw.dp_size > 1 else default_dp,
            )
            out_path = self.task.project_root / ".evolith/xengine-rsi/hardware-profile.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
            return profile

        smi = self._ssh(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            timeout=30,
        )
        if smi.returncode:
            raise RemotePreflightError(
                f"Failed to query GPU capabilities on {self.destination}: {(smi.stderr + smi.stdout).strip()}"
            )
        topo = self._ssh(["nvidia-smi", "topo", "-m"], timeout=30)
        topo_txt = topo.stdout if topo.returncode == 0 else ""
        profile = infer_hardware_profile_from_probe(
            smi.stdout,
            topo_txt,
            prefer_pp2_on_dual_socket_pcie=prefer_pp2_on_dual_socket_pcie,
        )
        out_path = self.task.project_root / ".evolith/xengine-rsi/hardware-profile.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
        return profile

    def _check_docker(self) -> None:
        docker = self._ssh(["docker", "info", "--format", "{{.ServerVersion}}"])
        if docker.returncode:
            if self.task.remote_sudo:
                pw = os.environ.get("SSHPASS", "")
                sudo_cmd = (
                    f"printf '%s\\n' {shlex.quote(pw)} | sudo -S -p '' docker info --format '{{{{.ServerVersion}}}}'"
                    if pw
                    else "sudo -n docker info --format '{{.ServerVersion}}'"
                )
                sudo_res = self._ssh(["bash", "-lc", sudo_cmd])
                if sudo_res.returncode == 0:
                    self._use_sudo_docker = True
                else:
                    detail = (sudo_res.stderr + sudo_res.stdout).strip()
                    raise RemotePreflightError(
                        f"Docker sudo access failed on {self.destination}: {detail}"
                    )
            else:
                detail = (docker.stderr + docker.stdout).strip()
                raise RemotePreflightError(
                    f"Docker access is required for {self.destination}; {detail}. "
                    "Grant the user Docker access; Evolith will not use sudo."
                )

    def _check_container_allocations(self) -> None:
        if self._is_ppu() or self._is_ascend():
            return
        docker = self._sudo_shell_prefix() + "docker"
        template = "requests={{json .HostConfig.DeviceRequests}}{{println}}{{range .Config.Env}}{{println .}}{{end}}"
        script = (
            f"set -eo pipefail; ids=$({docker} ps -q); for id in $ids; do "
            f'{docker} inspect -f {shlex.quote(template)} "$id" | '
            "sed -n -E '/^(requests|NVIDIA_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES)=/p'; done"
        )
        inventory = self._ssh(["bash", "-lc", script])
        if inventory.returncode:
            raise RemotePreflightError("Cannot establish container GPU allocations")
        wanted = set(self._expected_gpu_ids())
        for line in inventory.stdout.splitlines():
            key, _, value = line.partition("=")
            if key == "requests":
                for request in json.loads(value) or []:
                    ids = request.get("DeviceIDs")
                    if not ids or any(not i.isdecimal() or i in wanted for i in ids):
                        raise RemotePreflightError("Requested GPUs reserved by Docker")
            elif value.lower() not in ("", "none", "void"):
                if any(not i.isdecimal() or i in wanted for i in value.split(",")):
                    raise RemotePreflightError("Requested GPUs visible to an existing container")

    def preflight(self) -> None:
        self._check_gpus()
        self._check_docker()
        self._check_container_allocations()
        docker_bin = ["sudo", "-n", "docker"] if (self._use_sudo_docker and not os.environ.get("SSHPASS")) else ["docker"]
        py_expr = (
            "import json, pathlib, sys; d = pathlib.Path(sys.argv[1]); "
            "idx = d / 'model.safetensors.index.json'; "
            "missing = ([f for f in set(json.loads(idx.read_text()).get('weight_map', {}).values()) if not (d / f).is_file()] if idx.is_file() else []); "
            "sys.exit('missing shards: ' + str(sorted(missing)[:3])) if missing else print(json.loads((d / 'config.json').read_text())['model_type'])"
        )
        if self._use_sudo_docker and os.environ.get("SSHPASS"):
            pw = os.environ["SSHPASS"]
            model_check = self._ssh(
                [
                    "bash",
                    "-lc",
                    f"printf '%s\\n' {shlex.quote(pw)} | sudo -S -p '' docker run --rm --network=none --pull=never --entrypoint python3 "
                    f"-v {shlex.quote(f'{self.task.model_dir}:{self.task.model_dir}:ro')} "
                    f"{shlex.quote(self.task.image)} -c {shlex.quote(py_expr)} {shlex.quote(self.task.model_dir)}",
                ]
            )
        else:
            model_check = self._ssh(
                [
                    *docker_bin,
                    "run",
                    "--rm",
                    "--network=none",
                    "--pull=never",
                    "--entrypoint",
                    "python3",
                    "-v",
                    f"{self.task.model_dir}:{self.task.model_dir}:ro",
                    self.task.image,
                    "-c",
                    py_expr,
                    self.task.model_dir,
                ]
            )
        if model_check.returncode or model_check.stdout.strip().splitlines()[-1:] != [self.task.model_type]:
            raise RemotePreflightError(
                f"Model must be {self.task.model_type} at {self.task.model_dir}"
            )

    @staticmethod
    def _container_name(source_dir: str, output_path: str) -> str:
        parts = PurePosixPath(source_dir).parts
        scope = "-".join(parts[-3:]) if len(parts) >= 3 else "-".join(parts)
        stem = PurePosixPath(output_path).stem
        return f"evolith-{_sanitize_container_token(f'{scope}-{stem}')}"

    def _docker_gpus_spec(self) -> str:
        # Docker's `--gpus` uses CSV key=val parsing; comma-separated device IDs
        # must carry literal inner double quotes (`"device=0,1,..."`).
        device_csv = ",".join(self._expected_gpu_ids())
        return shlex.quote(f'"device={device_csv}"')

    def _docker_device_args(self) -> str:
        if self._is_ascend():
            hw = self.task.resolved_hardware_profile()
            devs = " ".join(f"--device=/dev/davinci{idx}" for idx in self._expected_gpu_ids())
            ctrl_devs = (
                "--device=/dev/davinci_manager --device=/dev/hisi_hdc "
                if hw.gpu_arch.startswith("ascend_950")
                else "--device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc "
            )
            return (
                "--ulimit memlock=-1:-1 "
                f"{ctrl_devs}"
                "-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro "
                "-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro "
                f"{devs}"
            )
        if self._is_ppu():
            devs = " ".join(f"--device=/dev/alixpu_ppu{idx}" for idx in self._expected_gpu_ids())
            return f"--ulimit memlock=-1:-1 --device=/dev/alixpu --device=/dev/alixpu_ctl {devs}"
        return f"--gpus {self._docker_gpus_spec()}"

    def _backend_docker_env(self, *, include_caches: bool = True) -> str:
        if self._is_ascend():
            hw = self.task.resolved_hardware_profile()
            die_csv = ",".join(self._expected_gpu_ids())
            cache_env = (
                "-e ASCEND_CACHE_PATH=/root/.cache/ascend "
                "-e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions "
                if include_caches
                else ""
            )
            return (
                f"-e XENGINE_BACKEND=ascend -e XENGINE_ASCEND_DP_SIZE={hw.dp_size} "
                f"-e ASCEND_RT_VISIBLE_DEVICES={shlex.quote(die_csv)} "
                "-e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True "
                "-e TASK_QUEUE_ENABLE=1 -e HCCL_BUFFSIZE=512 -e HCCL_WHITELIST_DISABLE=1 "
                f"{cache_env}"
            )
        if self._is_ppu():
            if include_caches:
                return (
                    '-e XENGINE_BACKEND=sail -e PCCL_SOCKET_IFNAME=lo '
                    '-e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions '
                    '-v "$HOME/evolith-rsi/container-cache/triton:/root/.triton" '
                    '-v "$HOME/evolith-rsi/container-cache/rtccache:/root/.rtccache" '
                )
            return "-e XENGINE_BACKEND=sail -e PCCL_SOCKET_IFNAME=lo "
        return ""

    def benchmark_script(
        self,
        source_dir: str,
        output_path: str,
        tiers: str,
        repeats: int,
        parity_path: str | None,
    ) -> str:
        hw = self.task.resolved_hardware_profile()
        metrics_name = PurePosixPath(output_path).name
        parity_name = PurePosixPath(parity_path).name if parity_path else None
        container_name = self._container_name(source_dir, output_path)
        overlay_dir = f"/tmp/{container_name}-overlay"
        quoted_model_dir = shlex.quote(self.task.model_dir)
        quoted_model_mount = shlex.quote(f"{self.task.model_dir}:{self.task.model_dir}:ro")
        is_ppu = self._is_ppu()
        is_ascend = self._is_ascend()
        is_non_nvidia = is_ppu or is_ascend
        py_bin = "/usr/local/bin/python3" if is_ppu else ("python3" if is_ascend else "/usr/bin/python3")
        xengine_bin = (
            '$([ -x ./target/release/xengine ] && echo ./target/release/xengine || echo /usr/local/bin/xengine)'
            if is_non_nvidia
            else "./target/release/xengine"
        )
        split_dp2_nvidia = hw.dp_size == 2 and not is_ascend
        replica_world = hw.tp_size * hw.pp_size if (hw.dp_size > 1 and not is_ascend) else hw.world_size
        common = (
            f"{xengine_bin} --world-size {replica_world} "
            f"--python {py_bin} --worker-root ./worker "
            f"--model-dir {quoted_model_dir} --allreduce-blocks 8 "
            f"--num-kv-pages {self.task.num_kv_pages} "
            f"--max-step-tokens {self.task.max_step_tokens} "
            f"--max-decoder-rows {self.task.max_step_tokens} "
            f"--max-pages-per-seq {self.task.max_pages_per_seq} --ready-timeout-secs 900 --step-timeout-secs 180 "
            f"--heartbeat-timeout-ms {self.task.heartbeat_timeout_ms}"
        )
        from evolith.core.topology import PrecisionTrack

        is_lossy = self.task.precision_track == PrecisionTrack.CALIBRATED_LOSSY
        greedy = ""
        if parity_name:
            exact_flag = "" if is_lossy else " --require-exact-cases prime_squares_table"
            greedy_env = "CUDA_VISIBLE_DEVICES=0,1,2,3 " if split_dp2_nvidia else ""
            greedy = (
                f"{greedy_env}{common} --max-seqs 16 --max-prefill-chunk {self.task.parity_prefill_chunk} "
                f"--verify-greedy-json {shlex.quote(self.task.parity_reference_json)} "
                f"--verify-output-json /workspace/results/{parity_name}{exact_flag}\n"
            )
            if is_lossy:
                q_par = shlex.quote(f"/workspace/results/{parity_name}")
                greedy += (
                    f"{py_bin} -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]); "
                    "d = json.loads(p.read_text()); d[\"precision_track\"] = \"calibrated_lossy\"; "
                    "p.write_text(json.dumps(d, indent=2))' "
                    f"{q_par}\n"
                )
        if split_dp2_nvidia:
            q_tiers = shlex.quote(tiers)
            q_out = shlex.quote(f"/workspace/results/{metrics_name}")
            benchmark = (
                f"DP0_TIERS=$(/usr/bin/python3 -c 'import sys; out=[]; "
                "[out.append(f\"{p[0]}:{max(1,int(p[1])//2)}:{max(1,int(p[2])//2)}:{p[3]}:{p[4]}\" if int(p[1])>=2 else s) "
                "for s in sys.argv[1].replace(\",\", \";\").split(\";\") if s.strip() for p in [s.split(\":\")]]; print(\";\".join(out))' "
                f"{q_tiers})\n"
                f"DP1_TIERS=$(/usr/bin/python3 -c 'import sys; out=[]; "
                "[out.append(f\"{p[0]}:{int(p[1])-int(p[1])//2}:{int(p[2])-int(p[2])//2}:{p[3]}:{p[4]}\") "
                "for s in sys.argv[1].replace(\",\", \";\").split(\";\") if s.strip() for p in [s.split(\":\")] if int(p[1])>=2]; print(\";\".join(out))' "
                f"{q_tiers})\n"
                f"if [ -n \"$DP1_TIERS\" ]; then\n"
                f"  CUDA_VISIBLE_DEVICES=0,1,2,3 {common} --shm-name xengine_dp0 --max-seqs 128 --max-prefill-chunk 2048 "
                f"--max-mixed-step-tokens 3072 --warmup-prompts 8 --repeats {repeats} --bench-tiers \"$DP0_TIERS\" "
                f"--metrics-output /workspace/results/dp0_{metrics_name} &\n"
                f"  DP0_PID=$!\n"
                f"  CUDA_VISIBLE_DEVICES=4,5,6,7 {common} --shm-name xengine_dp1 --max-seqs 128 --max-prefill-chunk 2048 "
                f"--max-mixed-step-tokens 3072 --warmup-prompts 8 --repeats {repeats} --bench-tiers \"$DP1_TIERS\" "
                f"--metrics-output /workspace/results/dp1_{metrics_name} &\n"
                f"  DP1_PID=$!\n"
                f"  wait \"$DP0_PID\"\n"
                f"  wait \"$DP1_PID\"\n"
                f"else\n"
                f"  CUDA_VISIBLE_DEVICES=0,1,2,3 {common} --shm-name xengine_dp0 --max-seqs 128 --max-prefill-chunk 2048 "
                f"--max-mixed-step-tokens 3072 --warmup-prompts 8 --repeats {repeats} --bench-tiers \"$DP0_TIERS\" "
                f"--metrics-output /workspace/results/dp0_{metrics_name}\n"
                f"fi\n"
                "/usr/bin/python3 -c '\n"
                "import json, pathlib, statistics, sys\n"
                "d0 = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
                "p1 = pathlib.Path(sys.argv[2])\n"
                "d1 = json.loads(p1.read_text()) if p1.is_file() else {\"tiers\": []}\n"
                "by_key1 = {(r[\"label\"], r[\"repeat\"]): r for r in d1.get(\"tiers\", [])}\n"
                "merged = []\n"
                "for r0 in d0.get(\"tiers\", []):\n"
                "    k = (r0[\"label\"], r0[\"repeat\"])\n"
                "    r = dict(r0)\n"
                "    if k in by_key1:\n"
                "        r1 = by_key1[k]\n"
                "        r[\"concurrency\"] = int(r0[\"concurrency\"]) + int(r1[\"concurrency\"])\n"
                "        r[\"num_prompts\"] = int(r0[\"num_prompts\"]) + int(r1[\"num_prompts\"])\n"
                "        r[\"output_throughput_tok_s\"] = float(r0[\"output_throughput_tok_s\"]) + float(r1[\"output_throughput_tok_s\"])\n"
                "        if \"total_throughput_tok_s\" in r0 and \"total_throughput_tok_s\" in r1:\n"
                "            r[\"total_throughput_tok_s\"] = float(r0[\"total_throughput_tok_s\"]) + float(r1[\"total_throughput_tok_s\"])\n"
                "        for lf in (\"median_ttft_ms\", \"mean_tpot_ms\", \"p99_tpot_ms\", \"p99_itl_ms\"):\n"
                "            if lf in r0 and lf in r1:\n"
                "                r[lf] = max(float(r0[lf]), float(r1[lf]))\n"
                "    merged.append(r)\n"
                "d0[\"world_size\"] = 8\n"
                "d0[\"dp_size\"] = 2\n"
                "d0[\"tp_size\"] = 4\n"
                "d0[\"tiers\"] = merged\n"
                "by_lbl = {}\n"
                "for r in merged: by_lbl.setdefault(r[\"label\"], []).append(r)\n"
                "d0[\"tier_aggregates\"] = [\n"
                "    {\n"
                "        \"label\": lbl,\n"
                "        \"median_output_throughput_tok_s\": statistics.median(x[\"output_throughput_tok_s\"] for x in rs),\n"
                "        \"median_ttft_ms\": statistics.median(x[\"median_ttft_ms\"] for x in rs),\n"
                "        \"mean_tpot_ms\": statistics.median(x[\"mean_tpot_ms\"] for x in rs),\n"
                "        \"p99_itl_ms\": statistics.median(x[\"p99_itl_ms\"] for x in rs),\n"
                "    }\n"
                "    for lbl, rs in by_lbl.items()\n"
                "]\n"
                "pathlib.Path(sys.argv[3]).write_text(json.dumps(d0, indent=2))\n"
                f"' /workspace/results/dp0_{metrics_name} /workspace/results/dp1_{metrics_name} {q_out}\n"
            )
        else:
            benchmark = (
                f"{common} --max-seqs 128 --max-prefill-chunk 2048 "
                "--max-mixed-step-tokens 3072 --warmup-prompts 16 "
                f"--repeats {repeats} --bench-tiers \"{tiers}\" "
                f"--metrics-output /workspace/results/{metrics_name}\n"
            )
        q_metrics_in_ctr = shlex.quote(f"/workspace/results/{metrics_name}")
        vram_probe_snip = (
            "/usr/bin/python3 -c '\n"
            "import json, pathlib, sys, time\n"
            "mpath = pathlib.Path(sys.argv[1])\n"
            "stop = pathlib.Path(\"/tmp/evolith_vram_stop\")\n"
            "peak = 0\n"
            "try:\n"
            "    import pynvml\n"
            "    pynvml.nvmlInit()\n"
            "    hs = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]\n"
            "    while not stop.exists():\n"
            "        cur = max((pynvml.nvmlDeviceGetMemoryInfo(h).used // (1024 * 1024) for h in hs), default=0)\n"
            "        if cur > peak: peak = cur\n"
            "        time.sleep(1.0)\n"
            "except Exception:\n"
            "    pass\n"
            "pathlib.Path(\"/tmp/evolith_peak_vram\").write_text(str(peak))\n"
            f"' {q_metrics_in_ctr} &\n"
            "EVOLITH_VRAM_PID=$!\n"
        )
        vram_stamp_snip = (
            "touch /tmp/evolith_vram_stop\n"
            'wait "$EVOLITH_VRAM_PID" 2>/dev/null || true\n'
            "/usr/bin/python3 -c '\n"
            "import json, pathlib, sys\n"
            "mpath, ppath = pathlib.Path(sys.argv[1]), pathlib.Path(\"/tmp/evolith_peak_vram\")\n"
            "peak = int(ppath.read_text().strip() or \"0\") if ppath.is_file() else 0\n"
            "if peak > 0 and mpath.is_file():\n"
            "    d = json.loads(mpath.read_text())\n"
            "    d[\"peak_vram_used_mib\"] = peak\n"
            "    for r in d.get(\"tiers\", []):\n"
            "        if isinstance(r, dict): r[\"peak_vram_used_mib\"] = peak\n"
            "    mpath.write_text(json.dumps(d, indent=2))\n"
            f"' {q_metrics_in_ctr}\n"
        )
        inner_cmd = (
            'set -euo pipefail\n'
            + 'rm -f /tmp/evolith_vram_stop /tmp/evolith_peak_vram\n'
            + 'EVOLITH_VRAM_PID=""\n'
            + 'trap \'touch /tmp/evolith_vram_stop >/dev/null 2>&1 || true; [ -n "$EVOLITH_VRAM_PID" ] && kill "$EVOLITH_VRAM_PID" >/dev/null 2>&1 || true; rm -rf /dev/shm/xengine* >/dev/null 2>&1 || true; chown -R "${HOST_UID}:${HOST_GID}" /workspace /root/.cache >/dev/null 2>&1 || true\' EXIT\n'
            + ("" if is_non_nvidia else _install_evokernels(py_bin))
            + ("" if is_non_nvidia else vram_probe_snip)
            + greedy
            + benchmark
            + ("" if is_non_nvidia else vram_stamp_snip)
        )
        device_args = self._docker_device_args()
        rustup_snip = self._rustup_env_snippet()
        overlay_snip = self._overlay_env_snippet(overlay_dir)
        sudo_pfx = self._sudo_shell_prefix()
        pp_env = (
            f"-e XENGINE_PIPELINE_PARALLEL_SIZE={hw.pp_size} -e XENGINE_DECODE_DEVICE_TOKENS=0 "
            f"-e XENGINE_PP_PREFILL_MICROBATCHES=1 "
            f"-e XENGINE_PP_DECODE_PIPELINE={'1' if hw.decode_pipeline_1f1b else '0'} "
            if hw.pp_size > 1
            else ""
        )
        backend_env = self._backend_docker_env(include_caches=True)
        worker_env = "".join(
            f"-e {shlex.quote(f'{k}={v}')} "
            for k, v in sorted(self.task.worker_env_overrides.items())
        )
        shm_sz = "64g" if (hw.dp_size > 1 or is_ascend) else "32g"
        if is_ppu:
            cache_mkdir = (
                'mkdir -p results "$HOME/evolith-rsi/container-cache/triton" '
                '"$HOME/evolith-rsi/container-cache/rtccache" '
                '"$HOME/evolith-rsi/container-cache/torch_extensions"'
            )
        elif is_ascend:
            cache_mkdir = (
                'mkdir -p results "$HOME/evolith-rsi/container-cache/ascend" '
                '"$HOME/evolith-rsi/container-cache/torch_extensions"'
            )
        else:
            cache_mkdir = 'mkdir -p results "$HOME/evolith-rsi/container-cache"'
        build_guard = (
            "if [ ! -x ./target/release/xengine ] && command -v cargo >/dev/null 2>&1; then"
            if is_non_nvidia
            else "if [ ! -x ./target/release/xengine ]; then"
        )
        entrypoint_flag = "" if is_non_nvidia else "--entrypoint bash "
        shell_cmd_prefix = "bash -lc" if is_non_nvidia else "-lc"
        cuda_slot_snip = (
            build_remote_flock_slot_snippet(
                lock_dir=self.task.cuda_init_slot_dir,
                stagger_s=self.task.cuda_init_slot_stagger_s,
                slot_label=container_name,
            )
            if self.task.enable_cuda_init_slot and not is_non_nvidia
            else ""
        )
        revision_env = ""
        if self._upstream_sha:
            revision = self._upstream_sha
            if len(revision) < 40:
                revision = subprocess.check_output(
                    ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
                    cwd=self.task.upstream_dir, text=True,
                ).strip()
            if not revision.startswith(self._upstream_sha) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("Archived upstream SHA did not resolve to an exact commit")
            revision_env = f"-e XENGINE_GIT_SHA={revision} "
        return f"""set -euo pipefail
trap 'rm -rf {shlex.quote(overlay_dir)} >/dev/null 2>&1 || true' EXIT
{rustup_snip}
cd {shlex.quote(source_dir)}
{cache_mkdir}
{build_guard}
  if [ -d "$HOME/evolith-rsi/cargo-vendor" ]; then
    CARGO_VENDOR_ARGS=(--offline --config "source.crates-io.replace-with='vendored-sources'" --config "source.vendored-sources.directory='$HOME/evolith-rsi/cargo-vendor'")
    cargo "${{CARGO_VENDOR_ARGS[@]}}" test --release -p xe-shm -p xe-scheduler --lib
    cargo "${{CARGO_VENDOR_ARGS[@]}}" build --release -p xe-server
  else
    cargo test --release -p xe-shm -p xe-scheduler --lib
    cargo build --release -p xe-server
  fi
fi
{overlay_snip}
{cuda_slot_snip}{sudo_pfx}docker run --rm --name {container_name} {device_args} --shm-size={shm_sz} --network=none --pull=never {entrypoint_flag}\\
  -v "$PWD:/workspace" -v "$HOME/evolith-rsi/container-cache:/root/.cache" -v {quoted_model_mount} -w /workspace \\
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \\
  -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \\
  -e VLLM_HOST_IP=127.0.0.1 -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \\
  {pp_env}{backend_env}{worker_env}{revision_env}"${{DOCKER_OVERLAY_ARGS[@]}}" {self.task.image} {shell_cmd_prefix} {shlex.quote(inner_cmd)}
"""

    def _remote_run(self, candidate_id: str, stage: str) -> str:
        return f"{self.task.remote_root}/runs/{candidate_id}/{stage}"

    def _upload_and_extract(self, archive: Path, remote_stage: str, source_name: str = "src") -> str:
        self._require_success(self._ssh(["mkdir", "-p", remote_stage]), "create remote stage")
        remote_archive = f"{remote_stage}/source.tar.gz"
        self._require_success(
            self._scp(str(archive), f"{self.destination}:{remote_archive}"), "upload source"
        )
        source_dir = f"{remote_stage}/{source_name}"
        self._require_success(self._ssh(["mkdir", "-p", source_dir]), "create source directory")
        self._require_success(
            self._ssh(["tar", "-xzf", remote_archive, "-C", source_dir]), "extract source"
        )
        return source_dir

    def _cleanup_orphan_container(self, container_name: str) -> None:
        try:
            self._ssh(
                [
                    "bash",
                    "-lc",
                    f"docker rm -f {shlex.quote(container_name)} >/dev/null 2>&1 || true; "
                    f"rm -rf {shlex.quote(f'/tmp/{container_name}-overlay')} >/dev/null 2>&1 || true",
                ],
                timeout=30,
            )
        except Exception:
            pass

    def probe_script(self, source_dir: str, probe_rel_path: str, output_rel_path: str) -> str:
        container_name = self._container_name(source_dir, "gpu-probe")
        overlay_dir = f"/tmp/{container_name}-overlay"
        is_ppu = self._is_ppu()
        is_ascend = self._is_ascend()
        is_non_nvidia = is_ppu or is_ascend
        py_bin = "/usr/local/bin/python3" if is_ppu else ("python3" if is_ascend else "/usr/bin/python3")
        device_args = self._docker_device_args()
        overlay_snip = self._overlay_env_snippet(overlay_dir)
        sudo_pfx = self._sudo_shell_prefix()
        backend_env = self._backend_docker_env(include_caches=False)
        entrypoint_flag = "" if is_non_nvidia else "--entrypoint bash "
        shell_cmd_prefix = "bash -lc" if is_non_nvidia else "-lc"
        cuda_slot_snip = (
            build_remote_flock_slot_snippet(
                lock_dir=self.task.cuda_init_slot_dir,
                stagger_s=self.task.cuda_init_slot_stagger_s,
                slot_label=container_name,
            )
            if self.task.enable_cuda_init_slot and not is_non_nvidia
            else ""
        )
        inner_cmd = (
            "set -euo pipefail\n"
            + 'trap \'rm -rf /dev/shm/xengine* >/dev/null 2>&1 || true; chown -R "${HOST_UID}:${HOST_GID}" /workspace >/dev/null 2>&1 || true\' EXIT\n'
            + "mkdir -p /workspace/results\n"
            + ("" if is_non_nvidia else _install_evokernels(py_bin))
            + f"PYTHONPATH=/workspace/worker {py_bin} "
            + f"{shlex.quote(probe_rel_path)} --output {shlex.quote(output_rel_path)}\n"
        )
        return f"""set -euo pipefail
trap 'rm -rf {shlex.quote(overlay_dir)} >/dev/null 2>&1 || true' EXIT
cd {shlex.quote(source_dir)}
{overlay_snip}
{cuda_slot_snip}{sudo_pfx}docker run --rm --name {container_name} {device_args} --shm-size=32g --network=none --pull=never {entrypoint_flag}\\
  -v "$PWD:/workspace" -w /workspace \\
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \\
  -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \\
  -e VLLM_HOST_IP=127.0.0.1 -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \\
  {backend_env}"${{DOCKER_OVERLAY_ARGS[@]}}" {self.task.image} {shell_cmd_prefix} {shlex.quote(inner_cmd)}
"""

    def run_fa4_probe(self, archive: Path, request: dict[str, object]) -> dict[str, object]:
        """Execute the controller's probe in a fresh offline container, independent of benchmark caches."""
        if request.get("image") != self.task.image:
            raise RemotePreflightError("FA4 image differs from the trusted gate contract")
        if self._is_ascend() or self._is_ppu():
            raise RemotePreflightError("FA4 execution needs a CUDA device")
        device = self._expected_gpu_ids()[0]
        if not device.isdecimal():
            raise RemotePreflightError("FA4 execution needs a numeric GPU index")
        self._check_gpus()
        self._check_docker()
        self._check_container_allocations()
        stage = self._require_success(
            self._ssh(["mktemp", "-d", "/tmp/evolith-fa4.XXXXXXXXXX"]), "create FA4 stage"
        ).strip()
        if not re.fullmatch(r"/tmp/evolith-fa4\.[a-zA-Z0-9]{10}", stage):
            raise RemoteInfraError("Invalid FA4 stage")
        try:
            driver = Path(__file__).with_name("fa4_probe.py")
            model_mount = ""
            if request.get("model_check") is not None:
                model_dir = self.task.model_dir
                if not re.fullmatch(r"/[A-Za-z0-9_./-]+", model_dir) or ".." in Path(model_dir).parts:
                    raise RemotePreflightError("Expected absolute model directory")
                model_mount = "".join(
                    f"--mount type=bind,src={model_dir}/{name},dst=/model/{name},readonly "
                    for name in ("config.json", "model.safetensors")
                )
                self._require_success(
                    self._scp(str(driver.with_name("fa4_model.py")), f"{self.destination}:{stage}/fa4_model.py"),
                    "upload model driver",
                )
            with tempfile.TemporaryDirectory() as temp:
                spec = Path(temp) / "request.json"
                spec.write_text(json.dumps(request), encoding="utf-8")
                verifier = driver.with_name("wheel_pin.py")
                for path, name in (
                    (spec, "request.json"), (driver, driver.name),
                    (verifier, verifier.name), (archive, "candidate.tar.gz"),
                ):
                    self._require_success(
                        self._scp(str(path), f"{self.destination}:{stage}/{name}"), f"upload {name}"
                    )
            script = (
                f'{self._sudo_shell_prefix()}docker run --rm --init --network none --pull=never '
                f'--gpus device={device} --cap-drop ALL --security-opt no-new-privileges '
                '--user "$(id -u):$(id -g)" --workdir /tmp --pids-limit 512 --memory 12g '
                '--shm-size 2g -e HOME=/tmp -e USER=evolith -e HF_HUB_OFFLINE=1 '
                f'{model_mount}-v {stage}:/probe:ro --entrypoint python3 {shlex.quote(self.task.image)} '
                '-I -B /probe/fa4_probe.py'
            )
            result = self._ssh(["bash", "-lc", script])
            if result.returncode == 255:
                raise RemoteInfraError("FA4 SSH transport failed")
            if result.returncode:
                raise ValueError(f"FA4 GPU driver failed: {result.stderr[-800:]}")
            reports = [line.removeprefix("EVOLITH_FA4 ") for line in result.stdout.splitlines()
                       if line.startswith("EVOLITH_FA4 ")]
            if len(reports) != 1:
                raise ValueError("expected exactly one FA4 GPU report")
            return json.loads(reports[0])
        finally:
            self._ssh(["rm", "-rf", "--", stage], timeout=60)

    def run_probe(
        self,
        probe_id: str,
        source_archive: Path,
        probe_script_file: Path,
        local_output: Path,
    ) -> Path:
        """Execute a fast isolated 8-GPU operator/collective microbenchmark probe without 475 GiB weights."""
        self._check_gpus()
        self._check_docker()
        stage = self._remote_run(probe_id, "probe")
        lock = f"{stage}/.lock"
        self._require_success(self._ssh(["mkdir", "-p", stage]), "create probe stage")
        self._require_success(self._ssh(["mkdir", lock]), "acquire probe lock")
        container_name = self._container_name(f"{stage}/src", "gpu-probe")
        try:
            source_dir = self._upload_and_extract(source_archive, stage)
            remote_probe = f"{source_dir}/_evolith_probe.py"
            self._require_success(
                self._scp(str(probe_script_file), f"{self.destination}:{remote_probe}"),
                "upload probe script",
            )
            script = self.probe_script(source_dir, "_evolith_probe.py", "results/probe.json")
            try:
                result = self._ssh(["bash", "-lc", script])
            except BaseException:
                self._cleanup_orphan_container(container_name)
                raise
            if result.returncode:
                self._cleanup_orphan_container(container_name)
                detail = (result.stderr + result.stdout).strip()[-4000:]
                err_cls = RemoteInfraError if result.returncode == 255 else RuntimeError
                raise err_cls(f"Remote GPU probe exited {result.returncode}: {detail}")
            return self._download(f"{source_dir}/results/probe.json", local_output)
        finally:
            self._cleanup_remote_stage(stage, lock)

    def gpu_smoke_script(self, source_dir: str, tests: tuple[str, ...]) -> str:
        container_name = self._container_name(source_dir, "gpu-smoke")
        overlay_dir = f"/tmp/{container_name}-overlay"
        test_args = " ".join(shlex.quote(t) for t in tests)
        is_ppu = self._is_ppu()
        is_ascend = self._is_ascend()
        is_non_nvidia = is_ppu or is_ascend
        py_bin = "/usr/local/bin/python3" if is_ppu else ("python3" if is_ascend else "/usr/bin/python3")
        device_args = self._docker_device_args()
        rustup_snip = self._rustup_env_snippet()
        overlay_snip = self._overlay_env_snippet(overlay_dir)
        sudo_pfx = self._sudo_shell_prefix()
        backend_env = self._backend_docker_env(include_caches=False)
        entrypoint_flag = "" if is_non_nvidia else "--entrypoint bash "
        shell_cmd_prefix = "bash -lc" if is_non_nvidia else "-lc"
        inner_cmd = (
            "set -euo pipefail\n"
            + 'trap \'rm -rf /dev/shm/xengine* >/dev/null 2>&1 || true; chown -R "${HOST_UID}:${HOST_GID}" /workspace >/dev/null 2>&1 || true\' EXIT\n'
            + ("" if is_non_nvidia else _install_evokernels(py_bin))
            + f"PYTHONPATH=/workspace/worker {py_bin} -m pytest -q -p no:cacheprovider "
            + f"{test_args}\n"
        )
        return f"""set -euo pipefail
trap 'rm -rf {shlex.quote(overlay_dir)} >/dev/null 2>&1 || true' EXIT
{rustup_snip}
cd {shlex.quote(source_dir)}
if [ -f Cargo.toml ] && command -v cargo >/dev/null 2>&1; then
  if [ -d "$HOME/evolith-rsi/cargo-vendor" ]; then
    CARGO_VENDOR_ARGS=(--offline --config "source.crates-io.replace-with='vendored-sources'" --config "source.vendored-sources.directory='$HOME/evolith-rsi/cargo-vendor'")
    cargo "${{CARGO_VENDOR_ARGS[@]}}" test --release -p xe-wire -p xe-kv -p xe-shm -p xe-scheduler --lib
  else
    cargo test --release -p xe-wire -p xe-kv -p xe-shm -p xe-scheduler --lib
  fi
fi
{overlay_snip}
{sudo_pfx}docker run --rm --name {container_name} {device_args} --shm-size=32g --network=none --pull=never {entrypoint_flag}\\
  -v "$PWD:/workspace" -w /workspace \\
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \\
  -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \\
  -e VLLM_HOST_IP=127.0.0.1 -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \\
  {backend_env}"${{DOCKER_OVERLAY_ARGS[@]}}" {self.task.image} {shell_cmd_prefix} {shlex.quote(inner_cmd)}
"""

    def gpu_smoke(self, candidate_id: str, source: Path) -> None:
        """
        Runs fast container-level SM120 Python/CUDA smoke tests in seconds before
        committing to full 475 GiB model loading and multi-tier benchmarks.
        """
        if not self.task.gpu_smoke_tests:
            return
        self._check_gpus()
        stage = self._remote_run(candidate_id, "smoke")
        lock = f"{stage}/.lock"
        self._require_success(self._ssh(["mkdir", "-p", stage]), "create smoke stage")
        self._require_success(self._ssh(["mkdir", lock]), "acquire smoke lock")
        container_name = self._container_name(f"{stage}/src", "gpu-smoke")
        try:
            source_dir = self._upload_and_extract(source, stage)
            script = self.gpu_smoke_script(source_dir, self.task.gpu_smoke_tests)
            try:
                result = self._ssh(["bash", "-lc", script])
            except BaseException:
                self._cleanup_orphan_container(container_name)
                raise
            if result.returncode:
                self._cleanup_orphan_container(container_name)
                detail = (result.stderr + result.stdout).strip()[-4000:]
                err_cls = RemoteInfraError if result.returncode == 255 else RuntimeError
                raise err_cls(f"Remote GPU smoke exited {result.returncode}: {detail}")
        finally:
            self._cleanup_remote_stage(stage, lock)

    def _run_benchmark(
        self,
        source_dir: str,
        output_path: str,
        tiers: str,
        repeats: int,
        parity_path: str | None,
    ) -> None:
        self._check_gpus()
        container_name = self._container_name(source_dir, output_path)
        script = self.benchmark_script(source_dir, output_path, tiers, repeats, parity_path)
        try:
            result = self._ssh(["bash", "-lc", script])
        except BaseException:
            self._cleanup_orphan_container(container_name)
            raise
        if result.returncode:
            self._cleanup_orphan_container(container_name)
            detail = (result.stderr + result.stdout).strip()[-4000:]
            err_cls = RemoteInfraError if result.returncode == 255 else RuntimeError
            raise err_cls(f"Remote benchmark exited {result.returncode}: {detail}")

    def _download(self, remote_path: str, local_path: Path) -> Path:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._require_success(
            self._scp(f"{self.destination}:{remote_path}", str(local_path)),
            "download evidence",
        )
        return local_path

    def _cleanup_remote_stage(self, remote_stage: str, lock: str) -> None:
        try:
            if self.task.keep_remote_stage:
                self._ssh(["rmdir", lock], timeout=30)
            else:
                self._ssh(["rm", "-rf", remote_stage], timeout=60)
        except Exception:
            pass

    def _cache_has_all_screen_tiers(self, path: Path) -> bool:
        expected = {
            item.split(":", 1)[0] for item in self.task.screen_tiers.split(";") if item
        }
        rows = self._load_valid_checkpoint(path)
        if not rows:
            return False
        present = {str(row.get("label", "")) for row in rows if isinstance(row, dict)}
        return expected.issubset(present)

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        """
        Measures and caches the frozen parent baseline on `screen_tiers` once per
        parent hash so every candidate's screen pass has an exact throughput/latency
        reference without redundant baseline runs.
        """
        cached = self.task.baseline_cache_dir / f"{baseline_hash[:16]}-screen-metrics.json"
        if cached.is_file() and self._cache_has_all_screen_tiers(cached):
            return cached
        stage_id = f"baseline-{baseline_hash[:12]}"
        stage = self._remote_run(stage_id, "screen")
        lock = f"{stage}/.lock"
        self._require_success(self._ssh(["mkdir", "-p", stage]), "create baseline screen stage")
        self._require_success(self._ssh(["mkdir", lock]), "acquire baseline screen lock")
        try:
            source_dir = self._upload_and_extract(baseline_archive, stage)
            metrics_remote = f"{stage}/metrics.json"
            self._run_benchmark(
                source_dir, metrics_remote, self.task.screen_tiers, self.task.screen_repeats, None
            )
            self._download(f"{source_dir}/results/metrics.json", cached)
            return cached
        finally:
            self._cleanup_remote_stage(stage, lock)

    def screen(self, candidate_id: str, source: Path, evidence: Path) -> Path:
        stage = self._remote_run(candidate_id, "screen")
        lock = f"{stage}/.lock"
        self._require_success(self._ssh(["mkdir", "-p", stage]), "create screen stage")
        self._require_success(self._ssh(["mkdir", lock]), "acquire screen lock")
        try:
            source_dir = self._upload_and_extract(source, stage)
            metrics_remote = f"{stage}/metrics.json"
            parity_remote = f"{stage}/parity.json"
            self._run_benchmark(
                source_dir,
                metrics_remote,
                self.task.screen_tiers,
                self.task.screen_repeats,
                parity_remote,
            )
            self._download(f"{source_dir}/results/parity.json", evidence / "screen-parity.json")
            out = self._download(
                f"{source_dir}/results/metrics.json", evidence / "screen-metrics.json"
            )
            return out
        finally:
            self._cleanup_remote_stage(stage, lock)

    @staticmethod
    def _load_valid_checkpoint(
        path: Path,
        *,
        expected_repeat: int | None = None,
    ) -> list[dict[str, object]] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return None
            if expected_repeat is not None and not matches_verification_round(payload, expected_repeat):
                return None
            tiers = payload.get("tiers")
            if isinstance(tiers, list) and tiers:
                return tiers
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _method_matches_round_orders(
        method_path: Path,
        expected_round_orders: list[list[str]],
    ) -> bool:
        if not method_path.is_file():
            return False
        try:
            payload = json.loads(method_path.read_text(encoding="utf-8"))
            return isinstance(payload, dict) and payload.get("round_orders") == expected_round_orders
        except (OSError, ValueError):
            return False

    def has_cached_verification(self, evidence: Path) -> bool:
        orders = [list(verification_round_order(i)) for i in range(self.task.repeats)]
        return (
            self._load_valid_checkpoint(evidence / "candidate-metrics.json") is not None
            and self._load_valid_checkpoint(evidence / "baseline-metrics.json") is not None
            and (evidence / "verify-parity.json").is_file()
            and self._method_matches_round_orders(evidence / "verification-method.json", orders)
            and all(
                (evidence / f"{role}-r{i}.json").is_file()
                for i, order in enumerate(orders) for role in order
            )
        )

    def _cached_pair(
        self, evidence: Path, repeat: int,
    ) -> dict[str, list[dict[str, object]]] | None:
        pair = {}
        if repeat == 0:
            parity = evidence / "verify-parity.json"
            if not parity.is_file() or check_benchmark_provenance(parity, expected_sha=self._upstream_sha):
                return None
        for role in verification_round_order(repeat):
            path = evidence / f"{role}-r{repeat}.json"
            rows = self._load_valid_checkpoint(path, expected_repeat=repeat)
            if not rows or check_benchmark_provenance(path, expected_sha=self._upstream_sha):
                return None
            try:
                for row in rows:
                    TierMetric.model_validate(row)
            except ValueError:
                return None
            pair[role] = rows
        return pair

    @staticmethod
    def _retire_checkpoints(evidence: Path, paths: list[Path]) -> None:
        existing = [path for path in paths if path.is_file()]
        if existing:
            previous = Path(tempfile.mkdtemp(prefix="superseded-", dir=evidence))
            for path in existing:
                path.rename(previous / path.name)

    def verify(
        self,
        candidate_id: str,
        baseline_archive: Path,
        candidate_archive: Path,
        evidence: Path,
    ) -> tuple[Path, Path, Path]:
        candidate_out = evidence / "candidate-metrics.json"
        baseline_out = evidence / "baseline-metrics.json"
        parity_local = evidence / "verify-parity.json"
        method_path = evidence / "verification-method.json"
        if self.has_cached_verification(evidence):
            return candidate_out, baseline_out, parity_local
        stage = self._remote_run(candidate_id, "verify")
        lock = f"{stage}/.lock"
        self._require_success(self._ssh(["mkdir", "-p", stage]), "create verify stage")
        self._require_success(self._ssh(["mkdir", lock]), "acquire verify lock")
        try:
            self._retire_checkpoints(evidence, [method_path, candidate_out, baseline_out])
            baseline_dir: str | None = None
            candidate_dir: str | None = None
            combined: dict[str, list[dict[str, object]]] = {"candidate": [], "baseline": []}
            round_orders: list[list[str]] = []
            for repeat in range(self.task.repeats):
                order = verification_round_order(repeat)
                round_orders.append(list(order))
                pair = self._cached_pair(evidence, repeat)
                if pair is not None:
                    for name, rows in pair.items():
                        combined[name].extend({**row, "repeat": repeat} for row in rows)
                    continue

                # Retire both arms before the first write so an interruption cannot
                # join one new measurement to an old peer on the next resume.
                prior = [evidence / f"{name}-r{repeat}.json" for name in order]
                if repeat == 0:
                    prior.append(parity_local)
                self._retire_checkpoints(evidence, prior)
                for name in order:
                    output_name = f"{name}-r{repeat}.json"
                    local_round = evidence / output_name
                    need_parity = name == "candidate" and repeat == 0
                    if name == "candidate":
                        if candidate_dir is None:
                            candidate_dir = self._upload_and_extract(
                                candidate_archive, stage, "candidate"
                            )
                        source_dir = candidate_dir
                    else:
                        if baseline_dir is None:
                            baseline_dir = self._upload_and_extract(
                                baseline_archive, stage, "baseline"
                            )
                        source_dir = baseline_dir

                    parity_remote = f"{stage}/parity.json" if need_parity else None
                    self._run_benchmark(
                        source_dir,
                        f"{stage}/{output_name}",
                        self.task.verify_tiers,
                        1,
                        parity_remote,
                    )
                    local = self._download(
                        f"{source_dir}/results/{output_name}", local_round
                    )
                    if need_parity:
                        self._download(f"{source_dir}/results/parity.json", parity_local)
                    payload = json.loads(local.read_text(encoding="utf-8"))
                    payload["repeat"] = repeat
                    payload["round_order"] = list(order)
                    local.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                    for row in payload["tiers"]:
                        row["repeat"] = repeat
                        combined[name].append(row)

            candidate_metrics = evidence / "candidate-metrics.json"
            baseline_metrics = evidence / "baseline-metrics.json"
            candidate_metrics.write_text(
                json.dumps({"tiers": combined["candidate"]}, indent=2), encoding="utf-8"
            )
            baseline_metrics.write_text(
                json.dumps({"tiers": combined["baseline"]}, indent=2), encoding="utf-8"
            )
            candidate_first_rounds = sum(
                1 for order in round_orders if order and order[0] == "candidate"
            )
            baseline_first_rounds = sum(
                1 for order in round_orders if order and order[0] == "baseline"
            )
            method_path.write_text(
                json.dumps(
                    {
                        "round_major_interleaved": True,
                        "alternating_ab_ba": True,
                        "balanced_ab_ba": candidate_first_rounds == baseline_first_rounds,
                        "candidate_first_rounds": candidate_first_rounds,
                        "baseline_first_rounds": baseline_first_rounds,
                        "repeats": self.task.repeats,
                        "round_orders": round_orders,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return candidate_metrics, baseline_metrics, parity_local
        finally:
            self._cleanup_remote_stage(stage, lock)

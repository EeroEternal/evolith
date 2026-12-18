"""Machine-wide CUDA-init anti-deadlock semaphore (`cuda_slot`).

Serializes overlapping heavy CUDA initialization phases (driver context init,
weight loading, JIT/Triton kernel loads, and CUDA-graph capture) across
processes, checkouts, containers, and users on a shared GPU host. Concurrent
CUDA context creations contend on NVIDIA driver kernel locks
(`os_acquire_rwlock_write`) and can leave processes in uninterruptible D-state.

Design invariants:
- Pure Python stdlib (zero third-party or cross-package imports) so `workbench`,
  `xengine`, and standalone CLI helpers can share one canonical implementation
  without violating package layering (`[Evolith-Arch-05]`).
- State persists in `<lock_dir>/state.json`, updated atomically via temp-file
  rename under a short `fcntl.flock` on `<lock_dir>/lock` (no lock held while
  polling).
- Holders and waiters record `(pid, proc_start_ticks)` so dead or PID-reused
  entries are reclaimed automatically on the next poll, and expired leases
  (`deadline`) self-heal after `hold_max_s`.
- Priority classes (`cold_verify > confirm > screen > workbench > scout/unit`)
  age upward by one rank per `aging_s` so lower-priority jobs never starve.
- Multi-rank TP/PP boots must acquire ONE slot at the coordinator/daemon level
  covering the whole rank group, never per rank (which would deadlock at
  distributed rendezvous).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import fcntl
import json
import os
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any
import uuid

SLOT_CLASS_RANK: dict[str, int] = {
    "hot_reload": 0,
    "hot_screen": 0,
    "cold_verify": 0,
    "final": 0,
    "confirm": 1,
    "screen": 2,
    "workbench": 3,
    "scout": 4,
    "microbench": 4,
    "unit": 4,
    "explore": 4,
}
DEFAULT_SLOT_CLASS = "explore"
DEFAULT_LOCK_DIR = "/tmp/evolith_cudaslot"

ENV_CONCURRENCY = "EVOLITH_CUDA_SLOT_CONCURRENCY"
ENV_STAGGER_S = "EVOLITH_CUDA_SLOT_STAGGER_S"
ENV_HOLD_MAX_S = "EVOLITH_CUDA_SLOT_HOLD_MAX_S"
ENV_SHORT_HOLD_S = "EVOLITH_CUDA_SLOT_SHORT_HOLD_S"
ENV_AGING_S = "EVOLITH_CUDA_SLOT_AGING_S"
ENV_FOREIGN_S = "EVOLITH_CUDA_SLOT_FOREIGN_S"
ENV_LOCK_DIR = "EVOLITH_CUDA_SLOT_DIR"
ENV_CLASS = "EVOLITH_CUDA_SLOT_CLASS"
ENV_PRIORITY = "EVOLITH_CUDA_SLOT_PRIORITY"
ENV_MARK = "EVOLITH_CUDA_SLOT_ID"
ENV_READY_FILE = "EVOLITH_CUDA_SLOT_READY"

FOREIGN_BOOT_MARKERS: tuple[str, ...] = (
    "xengine_worker",
    "xe-server",
    "sglang.launch_server",
    "vllm.entrypoints",
)

_RECENT_HISTORY_LIMIT = 50
_DEFAULT_POLL_S = 0.5


@dataclass(frozen=True)
class CudaSlotConfig:
    concurrency: int = 1
    stagger_s: float = 10.0
    hold_max_s: float = 240.0
    short_hold_s: float = 30.0
    aging_s: float = 600.0
    foreign_s: float = 90.0
    lock_dir: str = DEFAULT_LOCK_DIR


@dataclass
class CudaSlotLease:
    """One granted CUDA-init lease (`slot_id=None` when semaphore is disabled or degraded)."""

    slot_id: str | None
    slot_class: str
    what: str
    kind: str
    hold_max_s: float
    lock_dir: str = DEFAULT_LOCK_DIR
    waited_s: float = 0.0
    granted_epoch: float = 0.0
    error: str | None = None
    reason: str | None = None
    released: dict[str, Any] | None = None

    def env(self) -> dict[str, str]:
        return {ENV_MARK: self.slot_id} if self.slot_id else {}

    def record(self) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "slot_id": self.slot_id,
            "class": self.slot_class,
            "what": self.what,
            "kind": self.kind,
            "waited_s": self.waited_s,
            "hold_max_s": self.hold_max_s,
        }
        if self.error:
            rec["error"] = self.error
        if self.released:
            rec.update(self.released)
        return rec


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def load_slot_config(
    *,
    lock_dir: str | None = None,
    concurrency: int | None = None,
    stagger_s: float | None = None,
    hold_max_s: float | None = None,
    short_hold_s: float | None = None,
    aging_s: float | None = None,
    foreign_s: float | None = None,
    env: Mapping[str, str] | None = None,
) -> CudaSlotConfig:
    source = os.environ if env is None else env
    return CudaSlotConfig(
        concurrency=(
            max(0, int(concurrency))
            if concurrency is not None
            else int(_env_float(source, ENV_CONCURRENCY, 1.0))
        ),
        stagger_s=(
            max(0.0, float(stagger_s))
            if stagger_s is not None
            else _env_float(source, ENV_STAGGER_S, 10.0)
        ),
        hold_max_s=(
            max(0.0, float(hold_max_s))
            if hold_max_s is not None
            else _env_float(source, ENV_HOLD_MAX_S, 240.0)
        ),
        short_hold_s=(
            max(0.0, float(short_hold_s))
            if short_hold_s is not None
            else _env_float(source, ENV_SHORT_HOLD_S, 30.0)
        ),
        aging_s=(
            max(0.0, float(aging_s))
            if aging_s is not None
            else _env_float(source, ENV_AGING_S, 600.0)
        ),
        foreign_s=(
            max(0.0, float(foreign_s))
            if foreign_s is not None
            else _env_float(source, ENV_FOREIGN_S, 90.0)
        ),
        lock_dir=lock_dir or source.get(ENV_LOCK_DIR) or DEFAULT_LOCK_DIR,
    )


def resolve_slot_class(
    slot_class: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve priority class: `EVOLITH_CUDA_SLOT_PRIORITY` > explicit > `EVOLITH_CUDA_SLOT_CLASS`."""
    if slot_class is not None and slot_class not in SLOT_CLASS_RANK:
        raise ValueError(
            f"Unknown cuda slot class {slot_class!r}; expected one of {sorted(SLOT_CLASS_RANK)}"
        )
    source = os.environ if env is None else env
    for candidate in (
        source.get(ENV_PRIORITY),
        slot_class,
        source.get(ENV_CLASS),
    ):
        if candidate and candidate in SLOT_CLASS_RANK:
            return candidate
    return DEFAULT_SLOT_CLASS


def _proc_start_ticks(pid: int, proc_root: str = "/proc") -> str | None:
    """Return Linux `/proc/<pid>/stat` start-time ticks (field 22), or None if unavailable."""
    try:
        with open(f"{proc_root}/{int(pid)}/stat", encoding="utf-8") as fh:
            stat_tail = fh.read().rsplit(")", 1)[1].split()
            return stat_tail[19]
    except (OSError, IndexError, ValueError, TypeError):
        return None


def _is_pid_alive(
    pid: int | None,
    pstart: str | None,
    *,
    proc_root: str = "/proc",
) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    if os.path.isdir(proc_root):
        observed = _proc_start_ticks(int(pid), proc_root=proc_root)
        return observed is not None and (pstart is None or observed == pstart)
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _linux_boot_epoch(proc_root: str = "/proc") -> float | None:
    try:
        with open(f"{proc_root}/stat", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("btime "):
                    return float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def scan_cuda_boot_processes(
    *,
    proc_root: str = "/proc",
    markers: Sequence[str] = FOREIGN_BOOT_MARKERS,
) -> list[tuple[int, float, str | None]]:
    """Return `(pid, start_epoch, slot_id)` for GPU server processes visible under `/proc`."""
    if not os.path.isdir(proc_root):
        return []
    btime = _linux_boot_epoch(proc_root=proc_root)
    if btime is None:
        return []
    try:
        clk_tck = float(os.sysconf("SC_CLK_TCK"))
    except (AttributeError, ValueError, OSError):
        return []
    if clk_tck <= 0.0:
        return []

    out: list[tuple[int, float, str | None]] = []
    my_pid = os.getpid()
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return out
    mark_prefix = (ENV_MARK + "=").encode("utf-8")
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        try:
            with open(f"{proc_root}/{pid}/cmdline", "rb") as fh:
                cmd = fh.read().replace(b"\0", b" ").decode("utf-8", errors="replace")
            if not any(m in cmd for m in markers):
                continue
            with open(f"{proc_root}/{pid}/stat", encoding="utf-8") as fh:
                ticks = float(fh.read().rsplit(")", 1)[1].split()[19])
            start_epoch = btime + ticks / clk_tck
        except (OSError, IndexError, ValueError):
            continue
        slot_mark: str | None = None
        try:
            with open(f"{proc_root}/{pid}/environ", "rb") as fh:
                for kv in fh.read().split(b"\0"):
                    if kv.startswith(mark_prefix):
                        slot_mark = (
                            kv.split(b"=", 1)[1].decode("utf-8", errors="replace") or None
                        )
                        break
        except OSError:
            pass
        out.append((pid, start_epoch, slot_mark))
    return out


def detect_foreign_boots(
    state: Mapping[str, Any],
    procs: Sequence[tuple[int, float, str | None]],
    now: float,
    foreign_s: float,
) -> list[dict[str, Any]]:
    """Identify young GPU server processes booting outside active leases (soft driver guard)."""
    if foreign_s <= 0.0:
        return []
    holders = state.get("holders", {})
    died_ids = {
        rec.get("id")
        for rec in state.get("recent", [])
        if isinstance(rec, dict) and rec.get("reason") == "holder_died"
    }
    foreign: list[dict[str, Any]] = []
    for pid, start_epoch, mark in procs:
        if (
            now - foreign_s < start_epoch <= now + 1.0
            and mark not in holders
            and (mark is None or mark in died_ids)
        ):
            foreign.append({"pid": pid, "age_s": round(now - start_epoch, 1), "slot": mark})
    return foreign


def _empty_state() -> dict[str, Any]:
    return {"holders": {}, "waiters": {}, "last_grant": 0.0, "recent": []}


def _load_state(path: str) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        if not (isinstance(raw, dict) and isinstance(raw.get("holders"), dict) and isinstance(raw.get("waiters"), dict)):
            return _empty_state()
        return {
            "holders": dict(raw["holders"]),
            "waiters": dict(raw["waiters"]),
            "last_grant": float(raw.get("last_grant") or 0.0),
            "recent": list(raw.get("recent") or []),
        }
    except (OSError, ValueError, TypeError):
        return _empty_state()


def _save_state_atomic(lock_dir: str, state: Mapping[str, Any]) -> None:
    fd, tmp_path = tempfile.mkstemp(dir=lock_dir, prefix=".state.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, sort_keys=True)
        os.chmod(tmp_path, 0o666)
        os.replace(tmp_path, os.path.join(lock_dir, "state.json"))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


@contextlib.contextmanager
def _locked_state(lock_dir: str, *, write: bool = True) -> Iterator[dict[str, Any]]:
    old_umask = os.umask(0)
    try:
        os.makedirs(lock_dir, mode=0o777, exist_ok=True)
        fd = os.open(os.path.join(lock_dir, "lock"), os.O_RDWR | os.O_CREAT, 0o666)
    finally:
        os.umask(old_umask)
    with os.fdopen(fd, "r+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        state = _load_state(os.path.join(lock_dir, "state.json"))
        before = json.dumps(state, sort_keys=True)
        yield state
        if write and json.dumps(state, sort_keys=True) != before:
            _save_state_atomic(lock_dir, state)


def _record_release(
    state: dict[str, Any],
    slot_id: str,
    holder: Mapping[str, Any],
    reason: str,
    now: float,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": slot_id,
        "what": holder.get("what"),
        "class": holder.get("class"),
        "kind": holder.get("kind"),
        "pid": holder.get("pid"),
        "waited_s": holder.get("waited_s"),
        "held_s": round(max(0.0, now - float(holder.get("granted", now))), 3),
        "reason": reason,
        "released": now,
    }
    state["recent"] = (list(state.get("recent", [])) + [rec])[-_RECENT_HISTORY_LIMIT:]
    return rec


def prune_stale_entries(
    state: dict[str, Any],
    now: float,
    *,
    alive_fn: Callable[[int | None, str | None], bool] = _is_pid_alive,
) -> None:
    """Reclaim slots held by dead/expired processes and drop dead waiters."""
    holders: dict[str, Any] = state["holders"]
    for sid, holder in list(holders.items()):
        if not alive_fn(holder.get("pid"), holder.get("pstart")):
            _record_release(state, sid, holder, "holder_died", now)
            del holders[sid]
        elif now > float(holder.get("deadline") or 0.0):
            _record_release(state, sid, holder, "max_hold", now)
            del holders[sid]
    waiters: dict[str, Any] = state["waiters"]
    for wid, waiter in list(waiters.items()):
        if not alive_fn(waiter.get("pid"), waiter.get("pstart")):
            del waiters[wid]


def effective_rank(waiter: Mapping[str, Any], now: float, aging_s: float) -> int:
    """Compute aging-adjusted priority rank (lower is higher priority; 0 is top)."""
    raw_cls = str(waiter.get("class") or DEFAULT_SLOT_CLASS)
    rank = SLOT_CLASS_RANK.get(raw_cls, SLOT_CLASS_RANK[DEFAULT_SLOT_CLASS])
    if aging_s > 0.0:
        since_raw = waiter.get("since")
        since = now if since_raw is None else float(since_raw)
        age_steps = int(max(0.0, now - since) // aging_s)
        rank -= age_steps
    return max(0, rank)


def _estimated_duration(waiter: Mapping[str, Any]) -> float:
    raw = waiter.get("estimated_duration_s")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) >= 0.0:
        return float(raw)
    return float("inf")


def queue_order(state: Mapping[str, Any], now: float, aging_s: float) -> list[str]:
    """Return waiter IDs in service order: effective rank, SJF estimated duration, arrival time."""
    waiters = state.get("waiters", {})
    return sorted(
        waiters,
        key=lambda wid: (
            effective_rank(waiters[wid], now, aging_s),
            _estimated_duration(waiters[wid]),
            float(waiters[wid].get("since") or 0.0),
            wid,
        ),
    )


def is_grantable(
    state: Mapping[str, Any],
    waiter_id: str,
    now: float,
    *,
    concurrency: int,
    stagger_s: float,
    aging_s: float,
    foreign_count: int = 0,
) -> bool:
    free = concurrency - len(state.get("holders", {})) - foreign_count
    if free <= 0:
        return False
    last_grant = float(state.get("last_grant") or 0.0)
    if last_grant > now + 3600.0:
        last_grant = 0.0
    if now < last_grant + stagger_s:
        return False
    return waiter_id in queue_order(state, now, aging_s)[:free]


def _resolve_hold_max(kind: str, hold_max_s: float | None, cfg: CudaSlotConfig) -> float:
    if hold_max_s is not None:
        return max(0.0, float(hold_max_s))
    return cfg.hold_max_s if kind in ("server", "workbench", "container") else cfg.short_hold_s


def acquire_cuda_slot(
    what: str = "",
    slot_class: str | None = None,
    *,
    kind: str = "short",
    hold_max_s: float | None = None,
    estimated_duration_s: float | None = None,
    owner_pid: int | None = None,
    config: CudaSlotConfig | None = None,
    lock_dir: str | None = None,
    timeout_s: float | None = None,
    poll_s: float = _DEFAULT_POLL_S,
    proc_scanner: Callable[[], list[tuple[int, float, str | None]]] = scan_cuda_boot_processes,
    alive_fn: Callable[[int | None, str | None], bool] = _is_pid_alive,
) -> CudaSlotLease:
    """Block until a machine-wide CUDA-init slot is granted (or `timeout_s` expires).

    Degrades gracefully (returning a lease with `slot_id=None` and `error` set)
    if the lock directory is unwritable so coordinator/worker boots do not crash
    due to local `/tmp` permission issues.
    """
    resolved_cls = resolve_slot_class(slot_class)
    cfg = config or load_slot_config(lock_dir=lock_dir)
    hold = _resolve_hold_max(kind, hold_max_s, cfg)
    t0 = time.time()
    if cfg.concurrency <= 0:
        return CudaSlotLease(
            slot_id=None,
            slot_class=resolved_cls,
            what=what,
            kind=kind,
            hold_max_s=hold,
            lock_dir=cfg.lock_dir,
            granted_epoch=t0,
        )

    owner = int(owner_pid) if owner_pid is not None else os.getpid()
    owner_start = _proc_start_ticks(owner)
    my_pid = os.getpid()
    my_start = _proc_start_ticks(my_pid)
    wid = f"{my_pid}-{uuid.uuid4().hex[:8]}"
    waiter_entry: dict[str, Any] = {
        "pid": my_pid,
        "pstart": my_start,
        "class": resolved_cls,
        "what": what,
        "kind": kind,
        "since": t0,
        "owner": owner,
    }
    if estimated_duration_s is not None and float(estimated_duration_s) >= 0.0:
        waiter_entry["estimated_duration_s"] = float(estimated_duration_s)
    try:
        while True:
            if owner != my_pid and not alive_fn(owner, owner_start):
                raise RuntimeError(f"cuda_slot: owner pid {owner} exited while waiting")
            procs = proc_scanner()
            with _locked_state(cfg.lock_dir, write=True) as state:
                now = time.time()
                prune_stale_entries(state, now, alive_fn=alive_fn)
                state["waiters"].setdefault(wid, waiter_entry)
                foreign = detect_foreign_boots(state, procs, now, cfg.foreign_s)
                if is_grantable(
                    state,
                    wid,
                    now,
                    concurrency=cfg.concurrency,
                    stagger_s=cfg.stagger_s,
                    aging_s=cfg.aging_s,
                    foreign_count=len(foreign),
                ):
                    del state["waiters"][wid]
                    waited = round(max(0.0, now - t0), 3)
                    state["holders"][wid] = {
                        "pid": owner,
                        "pstart": owner_start,
                        "class": resolved_cls,
                        "what": what,
                        "kind": kind,
                        "since": t0,
                        "granted": now,
                        "deadline": now + hold,
                        "waited_s": waited,
                    }
                    state["last_grant"] = now
                    return CudaSlotLease(
                        slot_id=wid,
                        slot_class=resolved_cls,
                        what=what,
                        kind=kind,
                        hold_max_s=hold,
                        lock_dir=cfg.lock_dir,
                        waited_s=waited,
                        granted_epoch=now,
                    )
            if timeout_s is not None and (time.time() - t0) >= timeout_s:
                with contextlib.suppress(OSError):
                    with _locked_state(cfg.lock_dir, write=True) as state:
                        state["waiters"].pop(wid, None)
                raise TimeoutError(
                    f"cuda_slot timed out after {timeout_s:.1f}s waiting for `{what or resolved_cls}`"
                )
            time.sleep(max(0.02, float(poll_s)))
    except TimeoutError:
        raise
    except OSError as exc:
        return CudaSlotLease(
            slot_id=None,
            slot_class=resolved_cls,
            what=what,
            kind=kind,
            hold_max_s=hold,
            lock_dir=cfg.lock_dir,
            granted_epoch=time.time(),
            error=str(exc),
        )
    except BaseException:
        with contextlib.suppress(OSError):
            with _locked_state(cfg.lock_dir, write=True) as state:
                state["waiters"].pop(wid, None)
        raise


def release_cuda_slot(
    lease: CudaSlotLease | str | None,
    *,
    reason: str = "done",
    lock_dir: str | None = None,
) -> dict[str, Any] | None:
    """Release a granted slot lease (idempotent; safe if already reclaimed)."""
    if lease is None:
        return None
    if isinstance(lease, CudaSlotLease):
        slot_id = lease.slot_id
        resolved_dir = lock_dir or lease.lock_dir
    else:
        slot_id = lease
        resolved_dir = lock_dir or load_slot_config().lock_dir
    if not slot_id:
        return None
    rec: dict[str, Any] | None = None
    with contextlib.suppress(OSError):
        with _locked_state(resolved_dir, write=True) as state:
            now = time.time()
            holder = state["holders"].pop(slot_id, None)
            if holder is not None:
                rec = _record_release(state, slot_id, holder, reason, now)
            else:
                state["waiters"].pop(slot_id, None)
                for past in reversed(state.get("recent", [])):
                    if isinstance(past, dict) and past.get("id") == slot_id:
                        rec = dict(past)
                        break
    if isinstance(lease, CudaSlotLease) and rec is not None:
        lease.released = {"held_s": rec.get("held_s"), "reason": rec.get("reason")}
    return rec


@contextlib.contextmanager
def cuda_init_slot(
    what: str = "",
    slot_class: str | None = None,
    *,
    kind: str = "short",
    hold_max_s: float | None = None,
    config: CudaSlotConfig | None = None,
    lock_dir: str | None = None,
    timeout_s: float | None = None,
    poll_s: float = _DEFAULT_POLL_S,
) -> Iterator[CudaSlotLease]:
    """Context manager serializing one CUDA initialization window."""
    lease = acquire_cuda_slot(
        what=what,
        slot_class=slot_class,
        kind=kind,
        hold_max_s=hold_max_s,
        config=config,
        lock_dir=lock_dir,
        timeout_s=timeout_s,
        poll_s=poll_s,
    )
    try:
        yield lease
    except BaseException:
        lease.reason = lease.reason or "failed"
        raise
    finally:
        release_cuda_slot(lease, reason=lease.reason or "done")


def slot_status(
    *,
    config: CudaSlotConfig | None = None,
    lock_dir: str | None = None,
    proc_scanner: Callable[[], list[tuple[int, float, str | None]]] = scan_cuda_boot_processes,
    alive_fn: Callable[[int | None, str | None], bool] = _is_pid_alive,
) -> dict[str, Any]:
    """Inspect current holders, waiters, foreign boots, and recent releases."""
    cfg = config or load_slot_config(lock_dir=lock_dir)
    now = time.time()
    procs = proc_scanner()
    with _locked_state(cfg.lock_dir, write=False) as state:
        prune_stale_entries(state, now, alive_fn=alive_fn)
        ordered_waiters = [
            {
                "id": wid,
                "effective_rank": effective_rank(state["waiters"][wid], now, cfg.aging_s),
                "waited_s": round(max(0.0, now - float(state["waiters"][wid].get("since", now))), 1),
                **state["waiters"][wid],
            }
            for wid in queue_order(state, now, cfg.aging_s)
        ]
        foreign = detect_foreign_boots(state, procs, now, cfg.foreign_s)
        return {
            "config": {
                "concurrency": cfg.concurrency,
                "stagger_s": cfg.stagger_s,
                "hold_max_s": cfg.hold_max_s,
                "short_hold_s": cfg.short_hold_s,
                "aging_s": cfg.aging_s,
                "foreign_s": cfg.foreign_s,
                "lock_dir": cfg.lock_dir,
            },
            "holders": state["holders"],
            "waiters": ordered_waiters,
            "foreign_boots": foreign,
            "last_grant": state["last_grant"],
            "recent": state["recent"][-10:],
        }


def run_with_cuda_slot(
    argv: Sequence[str],
    *,
    what: str = "",
    slot_class: str | None = None,
    kind: str = "short",
    hold_max_s: float | None = None,
    config: CudaSlotConfig | None = None,
    lock_dir: str | None = None,
) -> int:
    """Run a child command under a CUDA-init lease with optional early-release ready file."""
    cfg = config or load_slot_config(lock_dir=lock_dir)
    ready_fd, ready_path = tempfile.mkstemp(prefix="evolith_cudaslot_ready.")
    os.close(ready_fd)
    os.unlink(ready_path)
    lease = acquire_cuda_slot(
        what=what or (argv[0] if argv else "cmd"),
        slot_class=slot_class,
        kind=kind,
        hold_max_s=hold_max_s,
        config=cfg,
    )
    released_flag = threading.Event()

    def _release_once(reason: str) -> None:
        if not released_flag.is_set():
            released_flag.set()
            release_cuda_slot(lease, reason=reason)

    env = dict(os.environ)
    env.update(lease.env())
    env[ENV_READY_FILE] = ready_path

    def _watch_ready(proc: subprocess.Popen[Any]) -> None:
        deadline = time.time() + lease.hold_max_s
        while proc.poll() is None and not released_flag.is_set():
            if os.path.exists(ready_path):
                _release_once("ready")
                return
            if time.time() >= deadline:
                _release_once("max_hold")
                return
            time.sleep(0.2)

    proc: subprocess.Popen[Any] | None = None
    try:
        proc = subprocess.Popen(list(argv), env=env)
        watcher = threading.Thread(target=_watch_ready, args=(proc,), daemon=True)
        watcher.start()
        rc = proc.wait()
        _release_once("exited")
        return int(rc)
    except KeyboardInterrupt:
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.send_signal(signal.SIGINT)
        _release_once("interrupted")
        return 130
    finally:
        _release_once("exited")
        with contextlib.suppress(OSError):
            os.unlink(ready_path)


def build_remote_flock_slot_snippet(
    *,
    lock_dir: str = DEFAULT_LOCK_DIR,
    stagger_s: float = 10.0,
    slot_label: str = "remote-gpu",
) -> str:
    """Return a portable Linux shell preamble serializing container CUDA boots via `flock`.

    Used by remote SSH scripts where the remote GPU host does not need `evolith`
    installed: acquires an exclusive `flock` on `<lock_dir>/remote.lock`, enforces
    the minimum inter-boot stagger gap, and releases cleanly on shell EXIT.
    """
    q_dir = shlex.quote(lock_dir)
    q_label = shlex.quote(slot_label)
    stagger_int = max(0, int(round(stagger_s)))
    return (
        f"EVOLITH_SLOT_DIR={q_dir}\n"
        'mkdir -p "$EVOLITH_SLOT_DIR"\n'
        'exec 9>"$EVOLITH_SLOT_DIR/remote.lock"\n'
        "flock -x 9\n"
        f"EVOLITH_SLOT_STAGGER={stagger_int}\n"
        'if [ "$EVOLITH_SLOT_STAGGER" -gt 0 ] && [ -f "$EVOLITH_SLOT_DIR/last_grant_epoch" ]; then\n'
        '  EVOLITH_LAST_GRANT="$(cat "$EVOLITH_SLOT_DIR/last_grant_epoch" 2>/dev/null || echo 0)"\n'
        '  EVOLITH_NOW="$(date +%s)"\n'
        '  EVOLITH_WAIT=$((EVOLITH_LAST_GRANT + EVOLITH_SLOT_STAGGER - EVOLITH_NOW))\n'
        '  if [ "$EVOLITH_WAIT" -gt 0 ]; then\n'
        '    sleep "$EVOLITH_WAIT"\n'
        "  fi\n"
        "fi\n"
        'date +%s > "$EVOLITH_SLOT_DIR/last_grant_epoch"\n'
        f"export {ENV_MARK}={q_label}-$$\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evolith-cuda-slot",
        description="Machine-wide CUDA-init anti-deadlock semaphore",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_acq = sub.add_parser("acquire", help="Acquire a CUDA-init slot and print slot_id")
    p_acq.add_argument("--class", dest="slot_class", default=None)
    p_acq.add_argument("--what", default="")
    p_acq.add_argument("--kind", default="short")
    p_acq.add_argument("--hold-max-s", type=float, default=None)
    p_acq.add_argument("--owner-pid", type=int, default=None)
    p_acq.add_argument("--lock-dir", default=None)

    p_rel = sub.add_parser("release", help="Release a granted CUDA-init slot")
    p_rel.add_argument("slot_id")
    p_rel.add_argument("--reason", default="done")
    p_rel.add_argument("--lock-dir", default=None)

    p_run = sub.add_parser("run", help="Run a command under a CUDA-init slot")
    p_run.add_argument("--class", dest="slot_class", default=None)
    p_run.add_argument("--what", default="")
    p_run.add_argument("--kind", default="short")
    p_run.add_argument("--hold-max-s", type=float, default=None)
    p_run.add_argument("--lock-dir", default=None)
    p_run.add_argument("command", nargs=argparse.REMAINDER)

    p_st = sub.add_parser("status", help="Show JSON status of active holders and waiters")
    p_st.add_argument("--lock-dir", default=None)

    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.cmd == "acquire":
        lease = acquire_cuda_slot(
            what=ns.what,
            slot_class=ns.slot_class,
            kind=ns.kind,
            hold_max_s=ns.hold_max_s,
            owner_pid=ns.owner_pid,
            lock_dir=ns.lock_dir,
        )
        print(lease.slot_id or "")
        return 0
    if ns.cmd == "release":
        release_cuda_slot(ns.slot_id, reason=ns.reason, lock_dir=ns.lock_dir)
        return 0
    if ns.cmd == "run":
        cmd = list(ns.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("run requires a command after `--`")
        return run_with_cuda_slot(
            cmd,
            what=ns.what,
            slot_class=ns.slot_class,
            kind=ns.kind,
            hold_max_s=ns.hold_max_s,
            lock_dir=ns.lock_dir,
        )
    if ns.cmd == "status":
        print(json.dumps(slot_status(lock_dir=ns.lock_dir), indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

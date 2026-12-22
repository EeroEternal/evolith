"""Weight-resident `xengine` hot-reload classifier, HTTP client, and dead-symbol guard.

Lives in `evolith.core` so both `evolith.xengine` (outer RSI loop) and any
future `evolith.workbench` / CLI helpers share one canonical, acyclic contract
(`[Evolith-Arch-01]`, `[Evolith-Arch-05]`).

Pairs directly with `xengine`'s `StepOpcode::ReloadForward` and opt-in
`POST /admin/hot-reload` endpoint (`--enable-hot-reload`).
"""

from __future__ import annotations

import ast
import json
import os
import re
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

WORKER_SRC_PREFIX = "worker/xengine_worker/"
ALLOWED_MODULE_PREFIX = "xengine_worker."
FORBIDDEN_HOT_MODULES: frozenset[str] = frozenset(
    {
        "xengine_worker.hot_reload",
        "xengine_worker.runtime_loop",
        "xengine_worker.shm_bridge",
        "xengine_worker.cli",
    }
)
OUT_OF_GRAPH_MODULE_PREFIXES: tuple[str, ...] = (
    "xengine_worker.multimodal.",
    "xengine_worker.sampler",
    "xengine_worker.exec_audit",
    "xengine_worker.capabilities",
)
INIT_ONLY_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "__init__",
        "__new__",
        "__init_subclass__",
        "__post_init__",
        "load_weights",
        "create_weights",
        "weight_loader",
        "close",
    }
)


class HotReloadTier(StrEnum):
    HOT_FAST = "hot_fast"
    HOT_GRAPH = "hot_graph"
    COLD_RESTART = "cold_restart"


class HotReloadModulePayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    module_name: str
    rel_path: str
    original_source: str
    new_source: str
    changed_symbols: tuple[str, ...] = ()


class PatchHotReloadPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    tier: HotReloadTier
    recapture_graphs: bool
    modules: tuple[HotReloadModulePayload, ...] = ()
    changed_symbol_tags: tuple[str, ...] = ()
    cold_reasons: tuple[str, ...] = ()

    @property
    def is_hot_eligible(self) -> bool:
        return self.tier in (HotReloadTier.HOT_FAST, HotReloadTier.HOT_GRAPH) and bool(
            self.modules
        )


class HotReloadResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    http_status: int
    ok: bool
    action: str = ""
    dirty: bool = False
    cold_reload_required: bool = False
    rebound_symbols: tuple[str, ...] = ()
    call_counts: dict[str, int] = Field(default_factory=dict)
    dead_symbols: tuple[str, ...] = ()
    counters_active: bool = False
    graph_recaptured: bool = False
    graph_stages: tuple[str, ...] = ()
    graph_recapture_ms: float = 0.0
    rolled_back: bool = False
    unwrapped_bindings: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class ResidentHotReloadResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    tier: HotReloadTier
    fallback_to_cold: bool = False
    dead_symbol_blocked: bool = False
    dead_edit_detected: bool = False
    blocked_symbols: tuple[str, ...] = ()
    newly_dead_symbols: tuple[str, ...] = ()
    live_call_counts: dict[str, int] = Field(default_factory=dict)
    apply_elapsed_ms: float = 0.0
    graph_recapture_ms: float = 0.0
    rollback_elapsed_ms: float = 0.0
    bench_metrics: dict[str, Any] = Field(default_factory=dict)
    reasons: tuple[str, ...] = ()


@runtime_checkable
class XEngineHotReloadClientProtocol(Protocol):
    def ping(self) -> HotReloadResponse: ...

    def apply(
        self,
        plan: PatchHotReloadPlan,
        *,
        flush_prefix_cache: bool = True,
        wrap_counters: bool = True,
    ) -> HotReloadResponse: ...

    def stats(self) -> HotReloadResponse: ...

    def disable_counters(self) -> HotReloadResponse: ...

    def rollback(
        self,
        *,
        flush_prefix_cache: bool = True,
        recapture_graphs: bool = True,
    ) -> HotReloadResponse: ...


def _is_benign_header_stmt(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import | ast.ImportFrom | ast.Pass):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return True
    if isinstance(node, ast.Try | ast.If):
        sub: list[ast.stmt] = list(node.body) + list(node.orelse)
        if isinstance(node, ast.Try):
            sub.extend(stmt for handler in node.handlers for stmt in handler.body)
            sub.extend(node.finalbody)
        return all(
            isinstance(
                stmt,
                ast.Import | ast.ImportFrom | ast.Assign | ast.AnnAssign | ast.Pass,
            )
            for stmt in sub
        )
    return False


def _stmt_identity(node: ast.stmt) -> tuple[Any, ...]:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return ("definition", node.name)
    if isinstance(node, ast.Assign):
        return ("assignment", tuple(ast.dump(t, include_attributes=False) for t in node.targets))
    if isinstance(node, ast.AnnAssign):
        return ("assignment", (ast.dump(node.target, include_attributes=False),))
    return ("statement", ast.dump(node, include_attributes=False))


def _class_base_signature(cls_node: ast.ClassDef) -> tuple[str, ...]:
    return tuple(ast.dump(base, include_attributes=False) for base in cls_node.bases) + tuple(
        ast.dump(kw, include_attributes=False) for kw in cls_node.keywords
    )


def _changed_class_members(
    old_cls: ast.ClassDef,
    new_cls: ast.ClassDef,
) -> tuple[list[str], list[str]]:
    changed_members: list[str] = []
    cold_reasons: list[str] = []
    if _class_base_signature(old_cls) != _class_base_signature(new_cls):
        cold_reasons.append(f"class `{new_cls.name}` bases/keywords changed")
        return changed_members, cold_reasons

    old_map = {
        _stmt_identity(stmt): (stmt, ast.dump(stmt, include_attributes=False))
        for stmt in old_cls.body
    }
    new_ids = {_stmt_identity(stmt) for stmt in new_cls.body}
    for key, (orig_stmt, _) in old_map.items():
        if key not in new_ids and not _is_benign_header_stmt(orig_stmt):
            cold_reasons.append(f"class `{new_cls.name}` deleted member `{key[1]}`")

    for stmt in new_cls.body:
        key = _stmt_identity(stmt)
        prev = old_map.get(key)
        dumped = ast.dump(stmt, include_attributes=False)
        if prev is not None and prev[1] == dumped:
            continue
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if stmt.name in INIT_ONLY_METHOD_NAMES:
                cold_reasons.append(
                    f"init-only method `{new_cls.name}.{stmt.name}` requires cold restart"
                )
            else:
                changed_members.append(f"{new_cls.name}.{stmt.name}")
        elif isinstance(stmt, ast.Assign | ast.AnnAssign):
            changed_members.append(f"{new_cls.name}.{key[1]}")
        elif not _is_benign_header_stmt(stmt):
            cold_reasons.append(f"imperative class body statement changed in `{new_cls.name}`")
    return changed_members, cold_reasons


def rel_path_to_xengine_module(rel_path: str) -> str | None:
    """Convert `worker/xengine_worker/.../*.py` to dotted `xengine_worker.*` module name."""
    norm = rel_path.strip().replace("\\", "/").lstrip("./")
    if not norm.startswith(WORKER_SRC_PREFIX) or not norm.endswith(".py"):
        return None
    if norm.endswith("/__init__.py"):
        return None
    mod = norm[len("worker/") : -len(".py")].replace("/", ".")
    parts = mod.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        return None
    return mod


def _classify_single_module(
    module_name: str,
    original_source: str,
    new_source: str,
) -> tuple[HotReloadTier, tuple[str, ...], tuple[str, ...]]:
    if not module_name.startswith(ALLOWED_MODULE_PREFIX):
        return (
            HotReloadTier.COLD_RESTART,
            (),
            (f"`{module_name}` is outside `{ALLOWED_MODULE_PREFIX}*`",),
        )
    if module_name in FORBIDDEN_HOT_MODULES:
        return (
            HotReloadTier.COLD_RESTART,
            (),
            (f"core control-plane module `{module_name}` requires cold restart",),
        )
    try:
        before = ast.parse(original_source)
        after = ast.parse(new_source)
    except SyntaxError as exc:
        return (
            HotReloadTier.COLD_RESTART,
            (),
            (f"{module_name}: SyntaxError ({exc.msg} at line {exc.lineno})",),
        )

    old_map = {
        _stmt_identity(stmt): (stmt, ast.dump(stmt, include_attributes=False))
        for stmt in before.body
    }
    new_ids = {_stmt_identity(stmt) for stmt in after.body}

    cold_reasons: list[str] = []
    changed_symbols: list[str] = []
    for key, (orig_stmt, _) in old_map.items():
        if key not in new_ids and not _is_benign_header_stmt(orig_stmt):
            cold_reasons.append(f"{module_name}: deleted top-level `{key[1]}`")

    for stmt in after.body:
        key = _stmt_identity(stmt)
        prev = old_map.get(key)
        dumped = ast.dump(stmt, include_attributes=False)
        if prev is not None and prev[1] == dumped:
            continue
        if isinstance(stmt, ast.ClassDef):
            if prev is not None and isinstance(prev[0], ast.ClassDef):
                members, cls_cold = _changed_class_members(prev[0], stmt)
                cold_reasons.extend(f"{module_name}: {reason}" for reason in cls_cold)
                changed_symbols.extend(members)
            else:
                changed_symbols.append(stmt.name)
        elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if stmt.name in INIT_ONLY_METHOD_NAMES:
                cold_reasons.append(f"{module_name}: init-only function `{stmt.name}` changed")
            else:
                changed_symbols.append(stmt.name)
        elif isinstance(stmt, ast.Import | ast.ImportFrom | ast.Assign | ast.AnnAssign):
            if isinstance(stmt, ast.Assign | ast.AnnAssign):
                changed_symbols.append(str(key[1]))
        elif not _is_benign_header_stmt(stmt):
            cold_reasons.append(f"{module_name}: top-level executable statement changed")

    if cold_reasons:
        return HotReloadTier.COLD_RESTART, tuple(changed_symbols), tuple(cold_reasons)

    is_out_of_graph = any(
        module_name == prefix or module_name.startswith(prefix)
        for prefix in OUT_OF_GRAPH_MODULE_PREFIXES
    )
    tier = HotReloadTier.HOT_FAST if is_out_of_graph else HotReloadTier.HOT_GRAPH
    return tier, tuple(changed_symbols), ()


def _classify_source_pairs(
    rel_list: list[str],
    read_pair: Callable[[str], tuple[str | None, str | None]],
) -> PatchHotReloadPlan:
    if not rel_list:
        return PatchHotReloadPlan(
            tier=HotReloadTier.COLD_RESTART,
            recapture_graphs=False,
            cold_reasons=("empty patch has no hot-reloadable modules",),
        )

    modules: list[HotReloadModulePayload] = []
    symbol_tags: list[str] = []
    cold_reasons: list[str] = []
    needs_graph_recapture = False

    for rel in rel_list:
        mod_name = rel_path_to_xengine_module(rel)
        if mod_name is None:
            cold_reasons.append(f"non-worker or non-hot-reloadable file `{rel}` changed")
            continue
        orig_src, new_src = read_pair(rel)
        if orig_src is None or new_src is None:
            cold_reasons.append(f"added or deleted worker module `{rel}` requires cold restart")
            continue
        if orig_src == new_src:
            continue
        tier, changed_syms, mod_cold = _classify_single_module(mod_name, orig_src, new_src)
        if tier == HotReloadTier.COLD_RESTART:
            cold_reasons.extend(mod_cold)
            continue
        if tier == HotReloadTier.HOT_GRAPH:
            needs_graph_recapture = True
        mod_short = mod_name.rsplit(".", 1)[-1]
        symbol_tags.extend(f"{mod_short}:{sym}" for sym in changed_syms)
        modules.append(
            HotReloadModulePayload(
                module_name=mod_name,
                rel_path=rel,
                original_source=orig_src,
                new_source=new_src,
                changed_symbols=changed_syms,
            )
        )

    if cold_reasons or not modules:
        return PatchHotReloadPlan(
            tier=HotReloadTier.COLD_RESTART,
            recapture_graphs=False,
            changed_symbol_tags=tuple(symbol_tags),
            cold_reasons=tuple(cold_reasons or ("no hot-reloadable Python definitions changed",)),
        )

    return PatchHotReloadPlan(
        tier=HotReloadTier.HOT_GRAPH if needs_graph_recapture else HotReloadTier.HOT_FAST,
        recapture_graphs=needs_graph_recapture,
        modules=tuple(modules),
        changed_symbol_tags=tuple(symbol_tags),
        cold_reasons=(),
    )


def _wheel_requires_restart(paths: list[str], candidate_dir: Path) -> bool:
    return (candidate_dir / "worker/third_party/evokernels.sha256").is_file() and any(
        re.match(r"^worker/xengine_worker/kernels_[a-z0-9_]+/", path) for path in paths
    )


def _wheel_restart_plan() -> PatchHotReloadPlan:
    return PatchHotReloadPlan(
        tier=HotReloadTier.COLD_RESTART,
        recapture_graphs=False,
        cold_reasons=("SM120 runtime imports the frozen EvoKernels wheel",),
    )


def classify_xengine_patch_for_hot_reload(
    changed_files: Iterable[str],
    baseline_dir: Path,
    candidate_dir: Path,
) -> PatchHotReloadPlan:
    """Classify a `xengine` candidate diff into `hot_fast`, `hot_graph`, or `cold_restart`."""
    rel_list = sorted({f.strip().replace("\\", "/").lstrip("./") for f in changed_files if f.strip()})

    if _wheel_requires_restart(rel_list, candidate_dir):
        return _wheel_restart_plan()

    def _read_from_dirs(rel: str) -> tuple[str | None, str | None]:
        base_file = baseline_dir / rel
        cand_file = candidate_dir / rel
        if not base_file.is_file() or not cand_file.is_file():
            return None, None
        return base_file.read_text(encoding="utf-8"), cand_file.read_text(encoding="utf-8")

    return _classify_source_pairs(rel_list, _read_from_dirs)


def classify_xengine_patch_from_archive(
    changed_files: Iterable[str],
    baseline_archive: Path,
    candidate_dir: Path,
) -> PatchHotReloadPlan:
    """Classify a `xengine` candidate diff reading baseline files directly from `baseline.tar.gz`."""
    rel_list = sorted({f.strip().replace("\\", "/").lstrip("./") for f in changed_files if f.strip()})
    if not rel_list:
        return PatchHotReloadPlan(
            tier=HotReloadTier.COLD_RESTART,
            recapture_graphs=False,
            cold_reasons=("empty patch has no hot-reloadable modules",),
        )
    if _wheel_requires_restart(rel_list, candidate_dir):
        return _wheel_restart_plan()
    if not baseline_archive.is_file():
        return PatchHotReloadPlan(
            tier=HotReloadTier.COLD_RESTART,
            recapture_graphs=False,
            cold_reasons=(f"baseline archive not found: {baseline_archive}",),
        )

    with tarfile.open(baseline_archive, "r:*") as tf:
        members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}

        def _read_from_archive(rel: str) -> tuple[str | None, str | None]:
            member = members.get(rel)
            cand_file = candidate_dir / rel
            if member is None or not cand_file.is_file():
                return None, None
            extracted = tf.extractfile(member)
            if extracted is None:
                return None, None
            return (
                extracted.read().decode("utf-8"),
                cand_file.read_text(encoding="utf-8"),
            )

        return _classify_source_pairs(rel_list, _read_from_archive)


def normalize_http_base_url(url: str) -> str:
    clean = url.strip().rstrip("/")
    if not clean.startswith(("http://", "https://")):
        raise ValueError(
            f"[Evolith-HotReload-01] Malformed hot-reload URL `{url}` | "
            "expected `http://host:port` or `https://host:port` | "
            "Fix: pass e.g. `http://127.0.0.1:18592`."
        )
    return clean


class DeadSymbolBlacklist:
    """Scenario-isolated 0ms CPU blacklist for symbols proven to have 0 runtime calls."""

    def __init__(self, path: Path, *, scenario_key: str) -> None:
        self.path = path
        self.scenario_key = scenario_key.strip() or "default"
        self._lock = threading.Lock()

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"scenarios": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"scenarios": {}}
        if not isinstance(data, dict) or not isinstance(data.get("scenarios"), dict):
            return {"scenarios": {}}
        return data

    def _save_unlocked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def entries(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            data = self._load_unlocked()
            bucket = data["scenarios"].get(self.scenario_key)
            if not isinstance(bucket, dict):
                return {}
            syms = bucket.get("dead_symbols")
            return dict(syms) if isinstance(syms, dict) else {}

    def check_plan(self, plan: PatchHotReloadPlan) -> tuple[str, ...]:
        """Return blocked symbol tags iff EVERY changed symbol in `plan` is known-dead."""
        if not plan.changed_symbol_tags:
            return ()
        known = self.entries()
        if not known:
            return ()
        if all(tag in known for tag in plan.changed_symbol_tags):
            return plan.changed_symbol_tags
        return ()

    def record_dead_symbols(
        self,
        dead_symbols: Iterable[str],
        *,
        candidate_id: str,
        reason: str = "0 runtime & graph-capture calls observed via /admin/hot-reload stats",
    ) -> list[str]:
        clean = sorted({s.strip() for s in dead_symbols if s and s.strip()})
        if not clean:
            return []
        with self._lock:
            data = self._load_unlocked()
            bucket = data["scenarios"].setdefault(
                self.scenario_key, {"dead_symbols": {}, "updated_ts": 0.0}
            )
            sym_map = bucket.setdefault("dead_symbols", {})
            added: list[str] = []
            now = round(time.time(), 3)
            for sym in clean:
                if sym not in sym_map:
                    added.append(sym)
                sym_map[sym] = {
                    "candidate_id": candidate_id,
                    "reason": reason,
                    "recorded_ts": now,
                }
            bucket["updated_ts"] = now
            self._save_unlocked(data)
            return added

    def clear_on_incumbent_advance(self, new_incumbent_id: str) -> None:
        """Clear scenario dead-symbol cache after an accepted incumbent shifts active paths."""
        with self._lock:
            data = self._load_unlocked()
            data["scenarios"][self.scenario_key] = {
                "dead_symbols": {},
                "cleared_by_incumbent": new_incumbent_id,
                "updated_ts": round(time.time(), 3),
            }
            self._save_unlocked(data)


class XEngineHotReloadClient:
    """Zero-dependency HTTP client for `xengine serve` `POST /admin/hot-reload`."""

    def __init__(
        self,
        admin_base_url: str,
        *,
        api_key: str = "",
        timeout_sec: float = 120.0,
    ) -> None:
        self.admin_base_url = normalize_http_base_url(admin_base_url)
        self.api_key = api_key.strip()
        self.timeout_sec = timeout_sec

    def _post(self, payload: dict[str, Any]) -> HotReloadResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.admin_base_url}/admin/hot-reload",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        status = 0
        raw_text = ""
        try:
            with opener.open(req, timeout=self.timeout_sec) as resp:
                status = int(resp.status)
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            raw_text = exc.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as exc:
            return HotReloadResponse(
                http_status=0,
                ok=False,
                action=str(payload.get("action") or ""),
                error=f"hot-reload transport error: {exc.reason}",
            )

        try:
            body = json.loads(raw_text) if raw_text.strip() else {}
        except ValueError:
            body = {"error": raw_text[:400]}
        if not isinstance(body, dict):
            body = {"raw": body}

        err_val = body.get("error")
        if isinstance(err_val, dict):
            err_msg = str(err_val.get("message") or err_val.get("code") or err_val)
        elif err_val is not None:
            err_msg = str(err_val)
        else:
            err_msg = None

        raw_counts = body.get("call_counts")
        counts = (
            {str(k): int(v) for k, v in raw_counts.items()}
            if isinstance(raw_counts, dict)
            else {}
        )
        return HotReloadResponse(
            http_status=status,
            ok=bool(body.get("ok", False)) and status == 200,
            action=str(body.get("action") or payload.get("action") or ""),
            dirty=bool(body.get("dirty", False)),
            cold_reload_required=bool(body.get("cold_reload_required", False)),
            rebound_symbols=tuple(str(x) for x in (body.get("rebound_symbols") or ())),
            call_counts=counts,
            dead_symbols=tuple(str(x) for x in (body.get("dead_symbols") or ())),
            counters_active=bool(body.get("counters_active", False)),
            graph_recaptured=bool(body.get("graph_recaptured", False)),
            graph_stages=tuple(str(x) for x in (body.get("graph_stages") or ())),
            graph_recapture_ms=float(body.get("graph_recapture_ms") or 0.0),
            rolled_back=bool(body.get("rolled_back", False)),
            unwrapped_bindings=int(body.get("unwrapped_bindings") or 0),
            elapsed_ms=float(body.get("elapsed_ms") or 0.0),
            error=err_msg,
            raw=body,
        )

    def ping(self) -> HotReloadResponse:
        return self._post({"action": "ping"})

    def apply(
        self,
        plan: PatchHotReloadPlan,
        *,
        flush_prefix_cache: bool = True,
        wrap_counters: bool = True,
    ) -> HotReloadResponse:
        return self._post(
            {
                "action": "apply",
                "flush_prefix_cache": flush_prefix_cache,
                "recapture_graphs": plan.recapture_graphs,
                "wrap_counters": wrap_counters,
                "modules": [
                    {
                        "module_name": mod.module_name,
                        "original_source": mod.original_source,
                        "new_source": mod.new_source,
                    }
                    for mod in plan.modules
                ],
            }
        )

    def stats(self) -> HotReloadResponse:
        return self._post({"action": "stats"})

    def disable_counters(self) -> HotReloadResponse:
        return self._post({"action": "disable_counters"})

    def rollback(
        self,
        *,
        flush_prefix_cache: bool = True,
        recapture_graphs: bool = True,
    ) -> HotReloadResponse:
        return self._post(
            {
                "action": "rollback",
                "flush_prefix_cache": flush_prefix_cache,
                "recapture_graphs": recapture_graphs,
            }
        )


def run_resident_hot_reload_screen(
    candidate_id: str,
    plan: PatchHotReloadPlan,
    *,
    client: XEngineHotReloadClientProtocol,
    blacklist: DeadSymbolBlacklist | None = None,
    probe_fn: Callable[[], tuple[bool, str]] | None = None,
    bench_fn: Callable[[], tuple[bool, dict[str, Any], str]] | None = None,
    keep_applied_on_pass: bool = False,
) -> ResidentHotReloadResult:
    """Execute the 5-stage resident hot-reload screening protocol.

    Stages:
      1. 0ms CPU dead-symbol blacklist guard.
      2. In-place `apply` (with graph recapture & call-count wrappers).
      3. Optional correctness probe (`probe_fn`) + `stats` dead-edit detection.
      4. `disable_counters` (zero wrapper overhead) + optional `bench_fn`.
      5. Atomic `rollback` unless `keep_applied_on_pass=True` and screening passed.
    """
    if not plan.is_hot_eligible:
        return ResidentHotReloadResult(
            passed=False,
            tier=plan.tier,
            fallback_to_cold=True,
            reasons=plan.cold_reasons or ("patch requires cold restart",),
        )

    if blacklist is not None:
        blocked = blacklist.check_plan(plan)
        if blocked:
            return ResidentHotReloadResult(
                passed=False,
                tier=plan.tier,
                dead_symbol_blocked=True,
                blocked_symbols=blocked,
                reasons=(
                    f"[Evolith-DeadSym-01] All edited symbols {list(blocked)} are in the scenario "
                    "dead-symbol blacklist (0 runtime/graph calls) | wastes GPU screening | "
                    "Fix: target a profiled active hotpath symbol instead.",
                ),
            )

    apply_resp = client.apply(plan, flush_prefix_cache=True, wrap_counters=True)
    if not apply_resp.ok:
        fallback = apply_resp.cold_reload_required or apply_resp.dirty or apply_resp.http_status in (0, 403, 404, 503)
        return ResidentHotReloadResult(
            passed=False,
            tier=plan.tier,
            fallback_to_cold=fallback,
            apply_elapsed_ms=apply_resp.elapsed_ms,
            reasons=(apply_resp.error or f"hot-reload apply failed (HTTP {apply_resp.http_status})",),
        )

    result: ResidentHotReloadResult | None = None
    should_rollback = True
    try:
        if probe_fn is not None:
            probe_ok, probe_msg = probe_fn()
            if not probe_ok:
                result = ResidentHotReloadResult(
                    passed=False,
                    tier=plan.tier,
                    apply_elapsed_ms=apply_resp.elapsed_ms,
                    graph_recapture_ms=apply_resp.graph_recapture_ms,
                    reasons=(f"resident hot-reload probe failed: {probe_msg}",),
                )

        if result is None:
            stats_resp = client.stats()
            live_counts = dict(stats_resp.call_counts)
            newly_dead = list(stats_resp.dead_symbols)
            if blacklist is not None and newly_dead:
                blacklist.record_dead_symbols(newly_dead, candidate_id=candidate_id)

            counted_rebound = [sym for sym in stats_resp.rebound_symbols if sym in live_counts]
            if counted_rebound and all(live_counts[sym] == 0 for sym in counted_rebound):
                result = ResidentHotReloadResult(
                    passed=False,
                    tier=plan.tier,
                    dead_edit_detected=True,
                    newly_dead_symbols=tuple(newly_dead),
                    live_call_counts=live_counts,
                    apply_elapsed_ms=apply_resp.elapsed_ms,
                    graph_recapture_ms=apply_resp.graph_recapture_ms,
                    reasons=(
                        f"[Evolith-DeadSym-02] Candidate `{candidate_id}` edited only dead symbols "
                        f"{counted_rebound} (0 runtime/graph-capture calls) | "
                        "Fix: target a live symbol observed in profiler hotspots.",
                    ),
                )

        if result is None:
            dis_resp = client.disable_counters()
            if not dis_resp.ok:
                result = ResidentHotReloadResult(
                    passed=False,
                    tier=plan.tier,
                    fallback_to_cold=dis_resp.dirty,
                    live_call_counts=live_counts,
                    apply_elapsed_ms=apply_resp.elapsed_ms,
                    graph_recapture_ms=apply_resp.graph_recapture_ms,
                    reasons=(dis_resp.error or "failed to unwrap hot-reload call counters",),
                )

        if result is None:
            bench_metrics: dict[str, Any] = {}
            if bench_fn is not None:
                bench_ok, bench_metrics, bench_msg = bench_fn()
                if not bench_ok:
                    result = ResidentHotReloadResult(
                        passed=False,
                        tier=plan.tier,
                        newly_dead_symbols=tuple(newly_dead),
                        live_call_counts=live_counts,
                        apply_elapsed_ms=apply_resp.elapsed_ms,
                        graph_recapture_ms=apply_resp.graph_recapture_ms,
                        bench_metrics=bench_metrics,
                        reasons=(f"resident hot-reload screen rejected: {bench_msg}",),
                    )

        if result is None:
            if keep_applied_on_pass:
                should_rollback = False
            result = ResidentHotReloadResult(
                passed=True,
                tier=plan.tier,
                newly_dead_symbols=tuple(newly_dead),
                live_call_counts=live_counts,
                apply_elapsed_ms=apply_resp.elapsed_ms,
                graph_recapture_ms=apply_resp.graph_recapture_ms,
                bench_metrics=bench_metrics,
            )
    finally:
        rollback_ms = 0.0
        if should_rollback:
            rb_resp = client.rollback(
                flush_prefix_cache=True,
                recapture_graphs=plan.recapture_graphs,
            )
            rollback_ms = rb_resp.elapsed_ms

    return result.model_copy(update={"rollback_elapsed_ms": rollback_ms})

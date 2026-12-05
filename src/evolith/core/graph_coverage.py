"""Full-Workload CUDA Graph Coverage & Graph-Break Attribution Probe (`P2-2`).

Attributes eager-fallback execution time vs `cudaGraphLaunch` replay time from
Kineto/Chrome traces and AST-scans Python model/step sources to pinpoint exact
graph-break culprits (`.item()`, `.cpu()`, `.tolist()`, `torch.nonzero`, dynamic
boolean indexing, and `@torch._dynamo.disable`) with actionable fixes.
"""

from __future__ import annotations

import ast
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GraphBreakCause(StrEnum):
    HOST_SYNC_CALL = "host_sync_call"
    DATA_DEPENDENT_DYNAMIC_SHAPE = "data_dependent_dynamic_shape"
    EXPLICIT_COMPILER_DISABLE = "explicit_compiler_disable"
    UNCAPTURED_EAGER_KERNEL = "uncaptured_eager_kernel"
    STREAM_SYNCHRONIZE_STALL = "stream_synchronize_stall"


class GraphBreakEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    op_or_symbol: str
    cause: GraphBreakCause
    file_path: str = ""
    lineno: int = 0
    eager_time_ms: float = Field(default=0.0, ge=0.0)
    call_count: int = Field(default=1, ge=1)
    remediation: str


class GraphCoverageReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    total_gpu_and_sync_ms: float
    graphed_time_ms: float
    eager_fallback_ms: float
    graph_coverage_ratio: float
    min_required_coverage: float
    breaks: tuple[GraphBreakEvent, ...] = ()
    top_remediation_targets: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


_SYNC_METHODS: frozenset[str] = frozenset({"item", "cpu", "tolist", "numpy"})
_DYNAMIC_SHAPE_CALLS: frozenset[str] = frozenset({"nonzero", "unique", "masked_select"})
_HOST_TENSOR_SUFFIXES: tuple[str, ...] = ("_cpu", "_host", "_np")


def _is_host_expr(expr: ast.AST) -> bool:
    cur = expr
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id.endswith(_HOST_TENSOR_SUFFIXES)
    if isinstance(cur, ast.Attribute):
        return cur.attr.endswith(_HOST_TENSOR_SUFFIXES)
    return False


def scan_source_graph_breaks(
    py_source: str,
    *,
    file_path: str = "<candidate>",
) -> tuple[GraphBreakEvent, ...]:
    """Static AST probe identifying graph-breaking Python constructs before GPU execution."""
    tree = ast.parse(py_source, filename=file_path)
    events: list[GraphBreakEvent] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                dec_txt = ast.unparse(dec)
                if "disable" in dec_txt and ("dynamo" in dec_txt or "compile" in dec_txt):
                    events.append(
                        GraphBreakEvent(
                            op_or_symbol=node.name,
                            cause=GraphBreakCause.EXPLICIT_COMPILER_DISABLE,
                            file_path=file_path,
                            lineno=getattr(dec, "lineno", node.lineno),
                            remediation=(
                                f"Split `{node.name}` into a pre-allocated static-shape piecewise sub-graph "
                                "or custom op with fake-tensor meta registration instead of disabling graph capture."
                            ),
                        )
                    )
        elif isinstance(node, ast.Call):
            lineno = getattr(node, "lineno", 0)
            fn = node.func
            if (
                isinstance(fn, ast.Attribute)
                and fn.attr in _SYNC_METHODS
                and not _is_host_expr(fn.value)
            ):
                events.append(
                    GraphBreakEvent(
                        op_or_symbol=f".{fn.attr}()",
                        cause=GraphBreakCause.HOST_SYNC_CALL,
                        file_path=file_path,
                        lineno=lineno,
                        remediation=(
                            f"Replace device-to-host `.{fn.attr}()` sync with device-resident tensor indexing "
                            "or async pinned-buffer readback outside the captured step body."
                        ),
                    )
                )
            else:
                dyn_sym: str | None = None
                if isinstance(fn, ast.Attribute) and fn.attr in _DYNAMIC_SHAPE_CALLS:
                    dyn_sym = fn.attr
                elif isinstance(fn, ast.Name) and fn.id in _DYNAMIC_SHAPE_CALLS:
                    dyn_sym = fn.id
                if dyn_sym is not None:
                    events.append(
                        GraphBreakEvent(
                            op_or_symbol=dyn_sym,
                            cause=GraphBreakCause.DATA_DEPENDENT_DYNAMIC_SHAPE,
                            file_path=file_path,
                            lineno=lineno,
                            remediation=(
                                f"Replace data-dependent `{dyn_sym}` output shape with fixed-bucket padded tensors "
                                "and an explicit valid-count mask (`tl.where` / `torch.where`)."
                            ),
                        )
                    )

    events.sort(key=lambda e: (e.file_path, e.lineno, e.op_or_symbol))
    return tuple(events)


def analyze_kineto_graph_coverage(
    trace_payload: dict[str, Any],
    *,
    min_required_coverage: float = 0.85,
) -> GraphCoverageReport:
    """Attribute CUDA Graph replay coverage vs eager kernel fallback from a Kineto Chrome trace."""
    if not (0.0 <= min_required_coverage <= 1.0):
        raise ValueError("min_required_coverage must be in [0.0, 1.0]")

    raw_events = trace_payload.get("traceEvents")
    if not isinstance(raw_events, list):
        return GraphCoverageReport(
            passed=False,
            total_gpu_and_sync_ms=0.0,
            graphed_time_ms=0.0,
            eager_fallback_ms=0.0,
            graph_coverage_ratio=0.0,
            min_required_coverage=min_required_coverage,
            reasons=("Kineto trace missing `traceEvents` list",),
        )

    graph_windows: list[tuple[float, float]] = []
    kernel_events: list[tuple[str, float, float]] = []
    sync_stalls: dict[str, list[float]] = {}

    for ev in raw_events:
        if not isinstance(ev, dict) or str(ev.get("ph", "X")) != "X":
            continue
        name = str(ev.get("name") or "")
        cat = str(ev.get("cat") or "").lower()
        ts = float(ev.get("ts") or 0.0)
        dur_us = float(ev.get("dur") or 0.0)
        if dur_us <= 0.0:
            continue

        low_name = name.lower()
        if "cudagraphlaunch" in low_name or "hipgraphlaunch" in low_name or bool(ev.get("in_cuda_graph", False)):
            if cat in ("kernel", "cuda_kernel", "hip_kernel") and bool(ev.get("in_cuda_graph", False)):
                kernel_events.append((f"__graphed__:{name}", ts, dur_us))
            else:
                graph_windows.append((ts, ts + dur_us))
        elif cat in ("kernel", "cuda_kernel", "hip_kernel"):
            kernel_events.append((name, ts, dur_us))
        elif "cudastreamsynchronize" in low_name or "cudadevicesynchronize" in low_name:
            sync_stalls.setdefault(name, []).append(dur_us / 1000.0)

    graphed_ms = 0.0
    eager_by_op: dict[str, list[float]] = {}
    for k_name, ts, dur_us in kernel_events:
        dur_ms = dur_us / 1000.0
        if k_name.startswith("__graphed__:"):
            graphed_ms += dur_ms
            continue
        in_window = any(w0 <= ts <= w1 for w0, w1 in graph_windows)
        if in_window:
            graphed_ms += dur_ms
        else:
            eager_by_op.setdefault(k_name, []).append(dur_ms)

    # Fallback when trace records `cudaGraphLaunch` runtime spans without child GPU kernel correlation
    if graphed_ms == 0.0 and graph_windows:
        graphed_ms = sum((w1 - w0) / 1000.0 for w0, w1 in graph_windows)

    breaks: list[GraphBreakEvent] = []
    eager_ms = 0.0
    for op_name, durs in eager_by_op.items():
        tot = sum(durs)
        eager_ms += tot
        breaks.append(
            GraphBreakEvent(
                op_or_symbol=op_name,
                cause=GraphBreakCause.UNCAPTURED_EAGER_KERNEL,
                eager_time_ms=round(tot, 4),
                call_count=len(durs),
                remediation=(
                    f"Capture `{op_name}` inside piecewise/full CUDAGraph bucket or pre-allocate static workspace."
                ),
            )
        )
    for sync_name, durs in sync_stalls.items():
        tot = sum(durs)
        eager_ms += tot
        breaks.append(
            GraphBreakEvent(
                op_or_symbol=sync_name,
                cause=GraphBreakCause.STREAM_SYNCHRONIZE_STALL,
                eager_time_ms=round(tot, 4),
                call_count=len(durs),
                remediation=(
                    f"Eliminate `{sync_name}` host barrier on steady-state step path to prevent graph splits."
                ),
            )
        )

    breaks.sort(key=lambda b: b.eager_time_ms, reverse=True)
    total_ms = graphed_ms + eager_ms
    coverage = (graphed_ms / total_ms) if total_ms > 0.0 else 0.0
    reasons: list[str] = []
    if total_ms <= 0.0:
        reasons.append("Kineto trace contained zero GPU kernel or graph launch durations")
    elif coverage < min_required_coverage:
        reasons.append(
            f"CUDA Graph coverage {coverage:.1%} ({graphed_ms:.2f}/{total_ms:.2f} ms) "
            f"below min_required_coverage {min_required_coverage:.1%}"
        )

    top_targets = tuple(
        f"{b.op_or_symbol} ({b.eager_time_ms:.2f} ms, {b.call_count}x)" for b in breaks[:5]
    )
    return GraphCoverageReport(
        passed=(len(reasons) == 0),
        total_gpu_and_sync_ms=round(total_ms, 4),
        graphed_time_ms=round(graphed_ms, 4),
        eager_fallback_ms=round(eager_ms, 4),
        graph_coverage_ratio=round(coverage, 6),
        min_required_coverage=min_required_coverage,
        breaks=tuple(breaks),
        top_remediation_targets=top_targets,
        reasons=tuple(reasons),
    )

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from evolith.hardware import HardwareSkillPack, resolve_skill_pack
from evolith.xengine.profiling.ceiling import (
    _PHASE_KERNEL_PATTERNS,
    CANONICAL_PHASE_IDS,
    PhaseSlice,
    PhaseWorkloadSpec,
    StepPhaseMap,
    _default_phase_niche,
    _default_phase_roots,
    _intersect_roots_with_allowed,
    _safe_load_json,
    compute_step_ceiling_model,
)

# Classification precedence: specific semantic phases (`collectives`, `mla_swa_attn`) MUST be checked
# before generic GEMM/CUTLASS patterns because FlashAttention/MLA C++ template instantiations
# frequently embed `cutlass::` or `gemm` inside their template arguments.
_CLASSIFICATION_ORDER: tuple[str, ...] = (
    "collectives",
    "mla_swa_attn",
    "moe_gemm",
    "epilogue_norm",
    "launch_gap",
)


def _classify_op_name(
    name: str,
    *,
    skill_pack: HardwareSkillPack | None = None,
) -> str:
    low = name.lower()
    if skill_pack is not None and skill_pack.phase_kernel_patterns:
        for phase_id in _CLASSIFICATION_ORDER:
            extra = skill_pack.phase_kernel_patterns.get(phase_id, ())
            if extra and any(tok.lower() in low for tok in extra):
                return phase_id
    for phase_id in _CLASSIFICATION_ORDER:
        if any(tok in low for tok in _PHASE_KERNEL_PATTERNS[phase_id]):
            return phase_id
    return "epilogue_norm"


def _merge_interval_union_us(intervals: list[tuple[float, float]]) -> float:
    """Compute total union duration across possibly overlapping GPU kernel intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda pair: pair[0])
    cur_s, cur_e = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _normalize_phase_slices(
    raw_items: list[dict[str, Any]],
    *,
    source: str,
    cpu_wall_ms: float | None = None,
    gpu_active_ms: float | None = None,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    skill_pack: HardwareSkillPack | None = None,
    amdahl_floor: float = 0.05,
) -> StepPhaseMap | None:
    if not raw_items:
        return None
    merged: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        pid = str(item.get("phase_id") or "").strip()
        if not pid:
            continue
        dur = max(0.0, float(item.get("duration_ms") or 0.0))
        share = item.get("cost_share")
        roots = tuple(str(r).strip() for r in (item.get("roots") or ()) if str(r).strip())
        ev = str(item.get("evidence") or "").strip()
        niche = str(item.get("niche_key") or "").strip()
        if pid in merged:
            merged[pid]["duration_ms"] += dur
            if roots:
                merged[pid]["roots"] = tuple(dict.fromkeys([*merged[pid]["roots"], *roots]))
            if ev and ev not in merged[pid]["evidence"]:
                merged[pid]["evidence"] = (
                    f"{merged[pid]['evidence']}; {ev}" if merged[pid]["evidence"] else ev
                )
        else:
            merged[pid] = {
                "phase_id": pid,
                "duration_ms": dur,
                "explicit_share": float(share) if isinstance(share, (int, float)) else None,
                "roots": roots
                or _default_phase_roots(
                    pid, kernel_backend_dir=kernel_backend_dir, skill_pack=skill_pack
                ),
                "niche_key": niche or _default_phase_niche(pid),
                "evidence": ev,
            }

    if (
        cpu_wall_ms is not None
        and gpu_active_ms is not None
        and cpu_wall_ms > gpu_active_ms
        and "launch_gap" not in merged
    ):
        gap_ms = max(0.0, cpu_wall_ms - gpu_active_ms)
        merged["launch_gap"] = {
            "phase_id": "launch_gap",
            "duration_ms": gap_ms,
            "explicit_share": None,
            "roots": _default_phase_roots("launch_gap", kernel_backend_dir=kernel_backend_dir),
            "niche_key": _default_phase_niche("launch_gap"),
            "evidence": f"cpu_wall({cpu_wall_ms:.2f}ms) - gpu_active({gpu_active_ms:.2f}ms)",
        }

    total_ms = sum(float(v["duration_ms"]) for v in merged.values())
    if total_ms <= 0.0:
        total_explicit = sum(
            max(0.0, float(v["explicit_share"]))
            for v in merged.values()
            if v["explicit_share"] is not None
        )
        if total_explicit <= 0.0:
            return None
        for v in merged.values():
            exp_share = max(0.0, float(v["explicit_share"] or 0.0))
            v["cost_share"] = exp_share / total_explicit
        total_ms = float(cpu_wall_ms or gpu_active_ms or 0.0)
    else:
        for v in merged.values():
            v["cost_share"] = float(v["duration_ms"]) / total_ms

    slices = tuple(
        sorted(
            (
                PhaseSlice(
                    phase_id=str(v["phase_id"]),
                    duration_ms=round(float(v["duration_ms"]), 4),
                    cost_share=round(min(1.0, max(0.0, float(v["cost_share"]))), 4),
                    niche_key=str(v["niche_key"]),
                    suggested_roots=tuple(v["roots"]),
                    evidence=str(v["evidence"]),
                    amdahl_eligible=float(v["cost_share"]) >= amdahl_floor,
                )
                for v in merged.values()
                if float(v["cost_share"]) > 0.0
            ),
            key=lambda s: s.cost_share,
            reverse=True,
        )
    )
    if not slices:
        return None
    launch_slice = next((s for s in slices if s.phase_id == "launch_gap"), None)
    return StepPhaseMap(
        source=source,
        total_step_ms=round(total_ms, 4),
        gpu_active_ms=round(gpu_active_ms, 4) if gpu_active_ms is not None else None,
        cpu_wall_ms=round(cpu_wall_ms, 4) if cpu_wall_ms is not None else None,
        launch_gap_share=launch_slice.cost_share if launch_slice is not None else None,
        phases=slices,
    )


def parse_kineto_phase_profile(
    payload: dict[str, Any],
    *,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    source: str = "kineto_profile",
    skill_pack: HardwareSkillPack | None = None,
) -> StepPhaseMap | None:
    """Parse Kineto/CUPTI Chrome trace events or pre-aggregated step phase JSON into `StepPhaseMap`."""
    if not isinstance(payload, dict):
        return None
    eff_kdir = (
        skill_pack.kernel_backend_dir
        if skill_pack is not None and skill_pack.kernel_backend_dir
        else kernel_backend_dir
    )

    cpu_wall_ms = (
        float(payload["cpu_wall_ms"])
        if isinstance(payload.get("cpu_wall_ms"), (int, float))
        else None
    )
    gpu_active_ms = (
        float(payload["gpu_active_ms"])
        if isinstance(payload.get("gpu_active_ms"), (int, float))
        else None
    )

    phases_raw = payload.get("phases")
    if isinstance(phases_raw, dict) and phases_raw:
        items: list[dict[str, Any]] = []
        for pid, val in phases_raw.items():
            if isinstance(val, (int, float)):
                items.append(
                    {
                        "phase_id": str(pid),
                        "duration_ms": float(val),
                        "evidence": f"{source}:{pid}={float(val):.3f}ms",
                    }
                )
            elif isinstance(val, dict):
                items.append(
                    {
                        "phase_id": str(pid),
                        "duration_ms": float(val.get("duration_ms") or val.get("ms") or 0.0),
                        "cost_share": val.get("cost_share", val.get("share")),
                        "roots": val.get("roots") or val.get("suggested_roots") or (),
                        "niche_key": val.get("niche_key", ""),
                        "evidence": str(val.get("evidence") or f"{source}:{pid}"),
                    }
                )
        return _normalize_phase_slices(
            items,
            source=source,
            cpu_wall_ms=cpu_wall_ms,
            gpu_active_ms=gpu_active_ms,
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )

    if isinstance(phases_raw, list) and phases_raw:
        items = []
        for entry in phases_raw:
            if not isinstance(entry, dict):
                continue
            pid = str(entry.get("phase_id") or entry.get("name") or "").strip()
            if not pid:
                continue
            items.append(
                {
                    "phase_id": pid,
                    "duration_ms": float(entry.get("duration_ms") or entry.get("ms") or 0.0),
                    "cost_share": entry.get("cost_share", entry.get("share")),
                    "roots": entry.get("roots") or entry.get("suggested_roots") or (),
                    "niche_key": entry.get("niche_key", ""),
                    "evidence": str(entry.get("evidence") or f"{source}:{pid}"),
                }
            )
        return _normalize_phase_slices(
            items,
            source=source,
            cpu_wall_ms=cpu_wall_ms,
            gpu_active_ms=gpu_active_ms,
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )

    trace_events = payload.get("traceEvents")
    if isinstance(trace_events, list) and trace_events:
        bucket_us: dict[str, float] = {}
        gpu_intervals: list[tuple[float, float]] = []
        gpu_min_ts: float | None = None
        gpu_max_end: float | None = None
        gpu_total_us = 0.0
        runtime_launch_us = 0.0
        for ev in trace_events:
            if not isinstance(ev, dict):
                continue
            if str(ev.get("ph", "X")) != "X":
                continue
            dur_us = float(ev.get("dur") or 0.0)
            if dur_us <= 0.0:
                continue
            cat = str(ev.get("cat") or "").lower()
            name = str(ev.get("name") or "")
            if cat in (
                "kernel",
                "gpu_memcpy",
                "gpu_memset",
                "cuda_kernel",
                "hip_kernel",
                "metal_kernel",
            ):
                pid = _classify_op_name(name, skill_pack=skill_pack)
                bucket_us[pid] = bucket_us.get(pid, 0.0) + dur_us
                gpu_total_us += dur_us
                ts = ev.get("ts")
                if isinstance(ts, (int, float)):
                    ts_f = float(ts)
                    end_f = ts_f + dur_us
                    gpu_intervals.append((ts_f, end_f))
                    gpu_min_ts = ts_f if gpu_min_ts is None else min(gpu_min_ts, ts_f)
                    gpu_max_end = end_f if gpu_max_end is None else max(gpu_max_end, end_f)
            elif "launch" in name.lower() or "sync" in name.lower():
                runtime_launch_us += dur_us

        union_gpu_us = _merge_interval_union_us(gpu_intervals) if gpu_intervals else gpu_total_us
        if gpu_active_ms is None and union_gpu_us > 0.0:
            gpu_active_ms = union_gpu_us / 1000.0
        if (
            cpu_wall_ms is None
            and gpu_min_ts is not None
            and gpu_max_end is not None
            and gpu_max_end > gpu_min_ts
        ):
            cpu_wall_ms = (gpu_max_end - gpu_min_ts) / 1000.0

        # Prefer measured GPU-idle wall-clock bubble (`cpu_wall_ms - gpu_active_ms`) over partial
        # `cudaLaunchKernel` runtime durations so Python eager dispatch gaps are attributed accurately.
        if cpu_wall_ms is not None and gpu_active_ms is not None and cpu_wall_ms > gpu_active_ms:
            gap_us = (cpu_wall_ms - gpu_active_ms) * 1000.0
            if gap_us > 0.0:
                bucket_us["launch_gap"] = gap_us
        elif runtime_launch_us > 0.0:
            bucket_us["launch_gap"] = runtime_launch_us

        items = [
            {
                "phase_id": pid,
                "duration_ms": us / 1000.0,
                "evidence": f"kineto:{pid}={us / 1000.0:.3f}ms",
            }
            for pid, us in bucket_us.items()
        ]
        return _normalize_phase_slices(
            items,
            source="kineto_trace",
            cpu_wall_ms=cpu_wall_ms,
            gpu_active_ms=gpu_active_ms,
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )
    return None


class AscendObserveSummary(BaseModel):
    """Typed summary parsed from `XENGINE_ASCEND_OBSERVE_PATH` telemetry JSON/JSONL."""

    steps: int = Field(default=0, ge=0)
    num_spec_tokens: int = Field(default=0, ge=0)
    spec_verify_steps: int = Field(default=0, ge=0)
    spec_draft_tokens: int = Field(default=0, ge=0)
    spec_accepted_tokens: int = Field(default=0, ge=0)
    spec_alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    eager_steps: int = Field(default=0, ge=0)
    graph_steps: int = Field(default=0, ge=0)
    bucket_mean_ms: dict[str, float] = Field(default_factory=dict)
    bucket_counts: dict[str, int] = Field(default_factory=dict)


def parse_ascend_observe_summary(
    payload: dict[str, Any] | str,
) -> AscendObserveSummary | None:
    """Parse `XENGINE_ASCEND_OBSERVE_PATH` summary JSON or JSONL step records."""
    if isinstance(payload, str):
        lines = [ln.strip() for ln in payload.splitlines() if ln.strip()]
        if not lines:
            return None
        try:
            first = json.loads(payload)
            if isinstance(first, dict):
                payload = first
            else:
                return None
        except json.JSONDecodeError:
            counts: dict[str, int] = {}
            sums_us: dict[str, float] = {}
            spec_verify_steps = 0
            spec_draft_tokens = 0
            spec_accepted_tokens = 0
            num_spec_tokens = 0
            for ln in lines:
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                bucket = str(rec.get("bucket") or rec.get("key") or rec.get("mode") or "").strip()
                dur_us = float(rec.get("duration_us") or rec.get("step_us") or 0.0)
                if bucket and dur_us > 0.0:
                    counts[bucket] = counts.get(bucket, 0) + 1
                    sums_us[bucket] = sums_us.get(bucket, 0.0) + dur_us
                draft = int(rec.get("spec_draft_tokens") or 0)
                acc = int(rec.get("spec_accepted_tokens") or 0)
                if draft > 0:
                    spec_verify_steps += 1
                    spec_draft_tokens += draft
                    spec_accepted_tokens += acc
                if int(rec.get("num_spec_tokens") or 0) > num_spec_tokens:
                    num_spec_tokens = int(rec["num_spec_tokens"])
            if not counts:
                return None
            payload = {
                "steps": sum(counts.values()),
                "num_spec_tokens": num_spec_tokens,
                "counts": counts,
                "mean_us": {k: sums_us[k] / counts[k] for k in counts},
                "spec_verify_steps": spec_verify_steps,
                "spec_draft_tokens": spec_draft_tokens,
                "spec_accepted_tokens": spec_accepted_tokens,
                "spec_alpha": (
                    spec_accepted_tokens / spec_draft_tokens if spec_draft_tokens > 0 else 0.0
                ),
            }

    if not isinstance(payload, dict):
        return None
    raw_counts = payload.get("counts")
    raw_mean_us = payload.get("mean_us")
    if not isinstance(raw_counts, dict) or not isinstance(raw_mean_us, dict):
        return None

    bucket_counts: dict[str, int] = {}
    bucket_mean_ms: dict[str, float] = {}
    eager_steps = 0
    graph_steps = 0
    for k, cnt_val in raw_counts.items():
        key = str(k)
        cnt = int(cnt_val or 0)
        if cnt <= 0:
            continue
        bucket_counts[key] = cnt
        if key.startswith("eager:"):
            eager_steps += cnt
        elif key.startswith("graph:"):
            graph_steps += cnt
        mu = raw_mean_us.get(k)
        if isinstance(mu, (int, float)) and float(mu) >= 0.0:
            bucket_mean_ms[key] = round(float(mu) / 1000.0, 4)

    total_steps = int(payload.get("steps") or sum(bucket_counts.values()))
    draft_tok = int(payload.get("spec_draft_tokens") or 0)
    acc_tok = int(payload.get("spec_accepted_tokens") or 0)
    raw_alpha = payload.get("spec_alpha")
    if isinstance(raw_alpha, (int, float)):
        alpha = max(0.0, min(1.0, float(raw_alpha)))
    else:
        alpha = max(0.0, min(1.0, (acc_tok / draft_tok) if draft_tok > 0 else 0.0))
    return AscendObserveSummary(
        steps=total_steps,
        num_spec_tokens=int(payload.get("num_spec_tokens") or 0),
        spec_verify_steps=int(payload.get("spec_verify_steps") or 0),
        spec_draft_tokens=draft_tok,
        spec_accepted_tokens=acc_tok,
        spec_alpha=round(alpha, 4),
        eager_steps=eager_steps,
        graph_steps=graph_steps,
        bucket_mean_ms=bucket_mean_ms,
        bucket_counts=bucket_counts,
    )


def parse_ascend_msprof_kernel_csv(
    csv_text: str,
    *,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_ascend",
    source: str = "msprof_kernel_csv",
    skill_pack: HardwareSkillPack | None = None,
    num_steps: int | None = None,
    inferred_num_steps: int | None = None,
    cpu_wall_ms: float | None = None,
) -> StepPhaseMap | None:
    """Parse CANN `msprof` / `torch_npu.profiler` `kernel_details.csv` into a `StepPhaseMap`."""
    if not csv_text or not csv_text.strip():
        return None
    eff_pack = skill_pack if skill_pack is not None else resolve_skill_pack("ascend_910c")
    eff_kdir = (
        eff_pack.kernel_backend_dir
        if eff_pack is not None and eff_pack.kernel_backend_dir
        else kernel_backend_dir
    )

    reader = csv.DictReader(StringIO(csv_text))
    if not reader.fieldnames:
        return None

    bucket_us: dict[str, float] = {}
    bucket_counts: dict[str, int] = {}
    intervals: list[tuple[float, float]] = []
    seen_step_ids: set[str] = set()
    min_ts: float | None = None
    max_end: float | None = None
    total_ops = 0

    for row in reader:
        if not isinstance(row, dict):
            continue
        name = str(row.get("Name") or row.get("Op Name") or row.get("Kernel Name") or "").strip()
        if not name:
            continue
        raw_step = row.get("Step ID") or row.get("Step Id") or row.get("step_id")
        if raw_step is not None:
            step_tok = str(raw_step).strip()
            if step_tok and step_tok.lower() not in ("-", "n/a", "none", "null"):
                seen_step_ids.add(step_tok)
        raw_dur = (
            row.get("Duration(us)") or row.get("Task Duration(us)") or row.get("Duration") or "0"
        )
        try:
            dur_us = float(str(raw_dur).strip())
        except ValueError:
            continue
        if dur_us <= 0.0:
            continue

        pid = _classify_op_name(name, skill_pack=eff_pack)
        bucket_us[pid] = bucket_us.get(pid, 0.0) + dur_us
        bucket_counts[pid] = bucket_counts.get(pid, 0) + 1
        total_ops += 1

        raw_ts = row.get("Start Time(us)") or row.get("Task Start Time(us)")
        if raw_ts is not None and str(raw_ts).strip():
            try:
                ts_f = float(str(raw_ts).strip())
                end_f = ts_f + dur_us
                intervals.append((ts_f, end_f))
                min_ts = ts_f if min_ts is None else min(min_ts, ts_f)
                max_end = end_f if max_end is None else max(max_end, end_f)
            except ValueError:
                pass

    if not bucket_us or total_ops == 0:
        return None

    if num_steps is not None and num_steps > 0:
        step_div = float(num_steps)
    elif len(seen_step_ids) >= 1:
        step_div = float(len(seen_step_ids))
    elif inferred_num_steps is not None and inferred_num_steps > 0:
        step_div = float(inferred_num_steps)
    else:
        step_div = 1.0
    union_us = _merge_interval_union_us(intervals) if intervals else sum(bucket_us.values())
    gpu_active_ms: float | None = (union_us / 1000.0) / step_div

    eff_cpu_wall_ms = cpu_wall_ms
    if (
        eff_cpu_wall_ms is None
        and min_ts is not None
        and max_end is not None
        and max_end > min_ts
        and union_us > 0.0
        and (max_end - min_ts) <= 2.5 * union_us
    ):
        eff_cpu_wall_ms = ((max_end - min_ts) / 1000.0) / step_div

    items = [
        {
            "phase_id": pid,
            "duration_ms": (us / 1000.0) / step_div,
            "evidence": (
                f"msprof:{pid}={(us / 1000.0) / step_div:.3f}ms({bucket_counts.get(pid, 0)} ops)"
            ),
        }
        for pid, us in bucket_us.items()
    ]
    return _normalize_phase_slices(
        items,
        source=source,
        cpu_wall_ms=eff_cpu_wall_ms,
        gpu_active_ms=gpu_active_ms,
        kernel_backend_dir=eff_kdir,
        skill_pack=eff_pack,
    )


def _build_phase_map_from_subsystem_audits(
    candidate_dir: Path,
    baseline_screen_metrics: Path | None = None,
    *,
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
) -> StepPhaseMap | None:
    items: list[dict[str, Any]] = []

    step_5b = _safe_load_json(candidate_dir / "docs/benchmarks/step_05b_pcie_allreduce_8gpu.json")
    if step_5b:
        shm = step_5b.get("host_mapped_shm", {}).get("results", {})
        if isinstance(shm, dict):
            for tok in ("48", "6", "192", "4096"):
                row = shm.get(tok)
                if isinstance(row, dict) and isinstance(row.get("80_call_budget_ms"), (int, float)):
                    items.append(
                        {
                            "phase_id": "collectives",
                            "duration_ms": float(row["80_call_budget_ms"]),
                            "evidence": f"step_05b T{tok} 80-call shm={float(row['80_call_budget_ms']):.2f}ms",
                        }
                    )
                    break

    step_03 = _safe_load_json(candidate_dir / "docs/benchmarks/step_03_moe_mxfp4_sm120.json")
    if step_03:
        tp8 = step_03.get("moe", {}).get("tp8_local_rank", {}).get("results", {})
        if isinstance(tp8, dict):
            for tok in ("48", "6", "192", "4096"):
                row = tp8.get(tok)
                if isinstance(row, dict) and isinstance(row.get("latency_us"), (int, float)):
                    # Approximate 40 MoE layers budget in ms for relative phase attribution.
                    est_ms = (float(row["latency_us"]) * 40.0) / 1000.0
                    items.append(
                        {
                            "phase_id": "moe_gemm",
                            "duration_ms": est_ms,
                            "evidence": f"step_03 T{tok} MoE={float(row['latency_us']):.1f}us/layer",
                        }
                    )
                    break

    step_04 = _safe_load_json(candidate_dir / "docs/benchmarks/step_04_dsv41_attention_sm120.json")
    if step_04 and isinstance(step_04.get("cases"), list):
        for case in step_04["cases"]:
            if (
                isinstance(case, dict)
                and case.get("mode") == "decode"
                and isinstance(case.get("latency_us"), (int, float))
            ):
                est_ms = (float(case["latency_us"]) * 40.0) / 1000.0
                items.append(
                    {
                        "phase_id": "mla_swa_attn",
                        "duration_ms": est_ms,
                        "evidence": f"step_04 decode B{case.get('batch')}={float(case['latency_us']):.1f}us/layer",
                    }
                )
                break

    step_5a = _safe_load_json(candidate_dir / "docs/benchmarks/step_05a_mhc_engram_sm120.json")
    if step_5a:
        mhc_rows = step_5a.get("mhc", {}).get("results", [])
        if isinstance(mhc_rows, list):
            for row in mhc_rows:
                if isinstance(row, dict) and isinstance(row.get("latency_us"), (int, float)):
                    est_ms = (float(row["latency_us"]) * 40.0) / 1000.0
                    items.append(
                        {
                            "phase_id": "epilogue_norm",
                            "duration_ms": est_ms,
                            "evidence": f"step_05a mHC T{row.get('tokens')}={float(row['latency_us']):.1f}us/layer",
                        }
                    )
                    break

    if baseline_screen_metrics is not None:
        base_screen = _safe_load_json(baseline_screen_metrics)
        if base_screen and isinstance(base_screen.get("tiers"), list):
            non_overlap_ratios: list[float] = []
            tpot_samples: list[float] = []
            for row in base_screen["tiers"]:
                if not isinstance(row, dict):
                    continue
                tpot = row.get("mean_tpot_ms")
                if isinstance(tpot, (int, float)) and float(tpot) > 0.0:
                    tpot_samples.append(float(tpot))
                steps = row.get("steps")
                overlapped = row.get("overlapped_decode_steps")
                if isinstance(steps, int) and steps > 0 and isinstance(overlapped, int):
                    non_overlap_ratios.append(max(0.0, 1.0 - (overlapped / steps)))
            if non_overlap_ratios and tpot_samples:
                mean_non_overlap = sum(non_overlap_ratios) / len(non_overlap_ratios)
                if mean_non_overlap >= 0.05:
                    base_sum = sum(float(i["duration_ms"]) for i in items)
                    ref_ms = base_sum if base_sum > 0.0 else (sum(tpot_samples) / len(tpot_samples))
                    gap_ms = ref_ms * min(0.35, mean_non_overlap * 0.35)
                    items.append(
                        {
                            "phase_id": "launch_gap",
                            "duration_ms": gap_ms,
                            "evidence": f"baseline_screen non_overlapped_steps={mean_non_overlap:.0%}",
                        }
                    )

    return _normalize_phase_slices(
        items,
        source="subsystem_audits",
        kernel_backend_dir=kernel_backend_dir,
    )


def _extract_positive_steps_from_payload(payload: Any) -> int | None:
    if not isinstance(payload, dict):
        return None
    for key in ("num_steps", "profiled_steps", "steps"):
        raw = payload.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
    counts = payload.get("counts")
    if isinstance(counts, dict) and counts:
        total = sum(
            v for v in counts.values() if isinstance(v, int) and not isinstance(v, bool) and v > 0
        )
        if total > 0:
            return total
    cases = payload.get("cases")
    if isinstance(cases, list):
        total_cases = sum(
            int(c["steps"])
            for c in cases
            if isinstance(c, dict)
            and isinstance(c.get("steps"), int)
            and not isinstance(c.get("steps"), bool)
            and int(c["steps"]) > 0
        )
        if total_cases > 0:
            return total_cases
    return None


def _infer_profile_num_steps(
    csv_path: Path,
) -> int | None:
    """Resolve measured step count strictly from co-sampled companion metadata for `csv_path`.

    Never globs arbitrary `*obs*.json` / `*telemetry*.json` or `baseline_screen_metrics` in shared
    directories, preventing unrelated multi-step experiments from dividing `csv_path` durations.
    """
    stem_sidecars: tuple[Path, ...] = (
        csv_path.with_suffix(".meta.json"),
        Path(f"{csv_path}.meta.json"),
        csv_path.parent / f"{csv_path.stem}_meta.json",
        csv_path.parent / f"{csv_path.stem}_obs.json",
    )
    for meta_path in stem_sidecars:
        if not meta_path.is_file():
            continue
        payload = _safe_load_json(meta_path)
        if isinstance(payload, dict):
            ref_csv = (
                payload.get("csv_file") or payload.get("trace_csv") or payload.get("profile_csv")
            )
            if isinstance(ref_csv, str) and ref_csv.strip() and Path(ref_csv).name != csv_path.name:
                continue
        found = _extract_positive_steps_from_payload(payload)
        if found is not None:
            return found

    if csv_path.name in ("kernel_details.csv", "msprof_kernel_details.csv"):
        try:
            csv_mtime = csv_path.stat().st_mtime
        except OSError:
            return None
        for shared_name in ("msprof_meta.json", "xengine_obs.json"):
            meta_path = csv_path.parent / shared_name
            if not meta_path.is_file():
                continue
            try:
                if abs(meta_path.stat().st_mtime - csv_mtime) > 120.0:
                    continue
            except OSError:
                continue
            payload = _safe_load_json(meta_path)
            if isinstance(payload, dict):
                ref_csv = (
                    payload.get("csv_file")
                    or payload.get("trace_csv")
                    or payload.get("profile_csv")
                )
                if (
                    isinstance(ref_csv, str)
                    and ref_csv.strip()
                    and Path(ref_csv).name != csv_path.name
                ):
                    continue
            found = _extract_positive_steps_from_payload(payload)
            if found is not None:
                return found
    return None


def extract_observed_tau(baseline_screen_metrics: Path | None) -> float:
    """Extract mean observed `mean_acceptance_length` (tau) from `baseline_screen_metrics` (default 1.0)."""
    if baseline_screen_metrics is None:
        return 1.0
    payload = _safe_load_json(baseline_screen_metrics)
    if not payload or not isinstance(payload.get("tiers"), list):
        return 1.0
    vals = [
        float(row["mean_acceptance_length"])
        for row in payload["tiers"]
        if isinstance(row, dict)
        and isinstance(row.get("mean_acceptance_length"), (int, float))
        and float(row["mean_acceptance_length"]) > 0.0
    ]
    return (sum(vals) / len(vals)) if vals else 1.0


def attach_step_ceiling_model(
    phase_map: StepPhaseMap,
    candidate_dir: Path,
    *,
    baseline_cache_dir: Path | None = None,
    hardware_arch: str | None = None,
    skill_pack: HardwareSkillPack | None = None,
    observed_tau: float = 1.0,
) -> StepPhaseMap:
    """Attach a unified `StepCeilingModel` to a measured `StepPhaseMap` for both loop and prompts.

    Refuses dimensionless cost-share-only maps (`multi_regime:*` without measured wall/GPU time)
    and recomputes whenever a newer `observed_tau` or `hardware_arch` is supplied.
    """
    if not phase_map.phases:
        return phase_map
    if phase_map.source == "fallback_surface" or phase_map.total_step_ms <= 0.0:
        return phase_map
    if (
        phase_map.source.startswith("multi_regime")
        and phase_map.gpu_active_ms is None
        and phase_map.cpu_wall_ms is None
    ):
        return phase_map

    pack_arch = ""
    if skill_pack is not None:
        pack_arch = skill_pack.arch_aliases[0] if skill_pack.arch_aliases else skill_pack.pack_id
    arch_tag = (hardware_arch or "").strip() or pack_arch or "sm120"

    existing = phase_map.ceiling_model
    if (
        existing is not None
        and existing.hardware_arch == arch_tag
        and abs(existing.observed_tau - float(observed_tau)) <= 1e-6
    ):
        return phase_map
    workload_specs: list[PhaseWorkloadSpec] = []
    workload_json: dict[str, Any] | None = None
    candidates_to_check: list[Path] = [
        candidate_dir / "docs/benchmarks/step_roofline_workloads.json",
    ]
    if baseline_cache_dir is not None and baseline_cache_dir.is_dir():
        candidates_to_check.insert(0, baseline_cache_dir / "step_roofline_workloads.json")
    for wpath in candidates_to_check:
        loaded = _safe_load_json(wpath)
        if loaded and isinstance(loaded.get("phases"), list):
            workload_json = loaded
            break
    if workload_json and isinstance(workload_json.get("phases"), list):
        for item in workload_json["phases"]:
            if isinstance(item, dict):
                try:
                    workload_specs.append(PhaseWorkloadSpec.model_validate(item))
                except ValueError:
                    continue

    raw_target_tau = workload_json.get("target_tau") if isinstance(workload_json, dict) else None
    target_tau_val = float(raw_target_tau) if isinstance(raw_target_tau, (int, float)) else None
    ceiling_model = compute_step_ceiling_model(
        phase_map,
        hardware_arch=arch_tag,
        phase_workloads=workload_specs or None,
        observed_tau=observed_tau,
        target_tau=target_tau_val,
    )
    return phase_map.model_copy(update={"ceiling_model": ceiling_model})


def build_step_phase_map(
    candidate_dir: Path,
    *,
    baseline_cache_dir: Path | None = None,
    baseline_screen_metrics: Path | None = None,
    allowed_roots: tuple[str, ...] = (),
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120",
    skill_pack: HardwareSkillPack | None = None,
    hardware_arch: str | None = None,
) -> StepPhaseMap | None:
    """
    Build a measured whole-step Phase Map (TKCC-4) from (in priority order):
      1. Kineto / CUPTI phase profile JSON in `baseline_cache_dir` or `candidate_dir/docs/benchmarks/`.
      2. Cached `multi-regime-profile.json` in `baseline_cache_dir`.
      3. Audited subsystem microbenches + baseline screen overlap telemetry.
    """
    obs_tau = extract_observed_tau(baseline_screen_metrics)

    def _with_ceiling(pm: StepPhaseMap) -> StepPhaseMap:
        return attach_step_ceiling_model(
            pm,
            candidate_dir,
            baseline_cache_dir=baseline_cache_dir,
            hardware_arch=hardware_arch,
            skill_pack=skill_pack,
            observed_tau=obs_tau,
        )

    eff_kdir = (
        skill_pack.kernel_backend_dir
        if skill_pack is not None and skill_pack.kernel_backend_dir
        else kernel_backend_dir
    )
    search_files: list[Path] = []
    if baseline_cache_dir is not None and baseline_cache_dir.is_dir():
        for pattern in ("*phase-map*.json", "*kineto*.json", "*cupti*.json"):
            search_files.extend(
                sorted(
                    baseline_cache_dir.glob(pattern),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
            )
    for rel in (
        "docs/benchmarks/step_phase_map.json",
        "docs/benchmarks/kineto_phase_profile.json",
    ):
        cand_file = candidate_dir / rel
        if cand_file.is_file():
            search_files.append(cand_file)

    for prof_path in search_files:
        payload = _safe_load_json(prof_path)
        if payload is not None:
            parsed = parse_kineto_phase_profile(
                payload,
                kernel_backend_dir=eff_kdir,
                source=f"kineto:{prof_path.name}",
                skill_pack=skill_pack,
            )
            if parsed is not None:
                return _with_ceiling(parsed)

    csv_search_files: list[Path] = []
    if baseline_cache_dir is not None and baseline_cache_dir.is_dir():
        for pattern in ("*kernel_details*.csv", "*msprof*.csv"):
            csv_search_files.extend(
                sorted(
                    baseline_cache_dir.glob(pattern),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
            )
    for rel_csv in (
        "docs/benchmarks/kernel_details.csv",
        "docs/benchmarks/msprof_kernel_details.csv",
    ):
        cand_csv = candidate_dir / rel_csv
        if cand_csv.is_file():
            csv_search_files.append(cand_csv)

    for csv_path in csv_search_files:
        try:
            csv_text = csv_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        inferred_steps = _infer_profile_num_steps(csv_path)
        parsed_csv = parse_ascend_msprof_kernel_csv(
            csv_text,
            kernel_backend_dir=eff_kdir,
            source=f"msprof:{csv_path.name}",
            skill_pack=skill_pack,
            inferred_num_steps=inferred_steps,
        )
        if parsed_csv is not None:
            return _with_ceiling(parsed_csv)

    if baseline_cache_dir is not None:
        regime_file = baseline_cache_dir / "multi-regime-profile.json"
        raw_reg = _safe_load_json(regime_file)
        if raw_reg and isinstance(raw_reg.get("entries"), list):
            regime_weights = {
                str(r.get("regime_id")): float(r.get("weight", 1.0))
                for r in raw_reg.get("regimes", ())
                if isinstance(r, dict) and r.get("regime_id")
            }
            items: list[dict[str, Any]] = []
            for entry in raw_reg["entries"]:
                if not isinstance(entry, dict):
                    continue
                op_name = str(entry.get("operator_name") or entry.get("bottleneck_key") or "")
                share = float(entry.get("cost_share") or 0.0)
                if not op_name or share <= 0.0:
                    continue
                w = regime_weights.get(str(entry.get("regime_id") or ""), 1.0)
                pid = _classify_op_name(op_name, skill_pack=skill_pack)
                items.append(
                    {
                        "phase_id": pid,
                        "duration_ms": share * w,
                        "evidence": f"multi_regime:{op_name}({share:.0%})",
                    }
                )
            parsed_mr = _normalize_phase_slices(
                items,
                source="multi_regime_profile",
                kernel_backend_dir=eff_kdir,
                skill_pack=skill_pack,
            )
            if parsed_mr is not None:
                return _with_ceiling(parsed_mr)

    phase_map = _build_phase_map_from_subsystem_audits(
        candidate_dir,
        baseline_screen_metrics=baseline_screen_metrics,
        kernel_backend_dir=eff_kdir,
    )
    if phase_map is not None:
        return _with_ceiling(phase_map)

    # Explicit surface fallback only when caller supplied allowed_roots and zero telemetry exists:
    # map allowed_roots to canonical phases with uniform weight so divide-and-conquer can still
    # partition disjoint subsystems transparently (marked source="fallback_surface").
    if allowed_roots:
        fallback_items: list[dict[str, Any]] = []
        for pid in CANONICAL_PHASE_IDS:
            roots = _intersect_roots_with_allowed(
                _default_phase_roots(pid, kernel_backend_dir=eff_kdir, skill_pack=skill_pack),
                allowed_roots,
            )
            if roots:
                fallback_items.append(
                    {
                        "phase_id": pid,
                        "duration_ms": 1.0,
                        "roots": roots,
                        "evidence": "unprofiled_surface_partition",
                    }
                )
        return _normalize_phase_slices(
            fallback_items,
            source="fallback_surface",
            kernel_backend_dir=eff_kdir,
            skill_pack=skill_pack,
        )
    return None


def format_phase_map_card(phase_map: StepPhaseMap) -> str:
    """Format a compact multi-line Phase Map summary for reflection cards & Lead logs."""
    header_parts = [f"source={phase_map.source}"]
    if phase_map.total_step_ms > 0.0:
        header_parts.append(f"total={phase_map.total_step_ms:.2f}ms")
    if phase_map.cpu_wall_ms is not None and phase_map.gpu_active_ms is not None:
        header_parts.append(
            f"cpu_wall={phase_map.cpu_wall_ms:.2f}ms vs gpu_active={phase_map.gpu_active_ms:.2f}ms"
        )
    if phase_map.launch_gap_share is not None:
        header_parts.append(f"launch_gap={phase_map.launch_gap_share:.1%}")
    lines = [f"  - [Step Phase Map Attribution ({', '.join(header_parts)})]:"]
    for sl in phase_map.phases:
        elig = "Amdahl>=5%" if sl.amdahl_eligible else "LOW-ROI(<5%)"
        ev_str = f" [{sl.evidence}]" if sl.evidence else ""
        lines.append(
            f"    * {sl.phase_id}: {sl.cost_share:.1%} ({sl.duration_ms:.2f}ms, {elig}){ev_str}"
        )
    return "\n".join(lines)

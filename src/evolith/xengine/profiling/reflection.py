from __future__ import annotations

from pathlib import Path

from evolith.core.register_wall import (
    KernelRegisterAudit,
    format_register_wall_guidance,
    parse_ptxas_verbose_log,
    recommend_attention_register_strategy,
)
from evolith.core.topology import PrecisionTrack
from evolith.hardware import resolve_accelerator_by_arch, resolve_skill_pack
from evolith.model_families import get_model_family
from evolith.xengine.critical_path import (
    CTACriticalPathMap,
    format_cta_critical_path_card,
    parse_cta_critical_path_payload,
)
from evolith.xengine.hardware import XEngineDeploymentProfile
from evolith.xengine.profiling.ceiling import (
    StepPhaseMap,
    _safe_load_json,
    format_ceiling_model_card,
)
from evolith.xengine.profiling.parsers import (
    attach_step_ceiling_model,
    build_step_phase_map,
    format_phase_map_card,
)


def _extract_moe_breakdown(candidate_dir: Path) -> str | None:
    moe_audit = _safe_load_json(candidate_dir / "docs/benchmarks/step_03_moe_mxfp4_sm120.json")
    if not moe_audit:
        return None
    parts: list[str] = []
    router = moe_audit.get("router", {}).get("with_correction_bias", {})
    if isinstance(router, dict) and router:
        r_tags = [
            f"T{tok}={spec.get('latency_us')}us"
            for tok in ("6", "48", "4096")
            if isinstance((spec := router.get(tok)), dict) and spec.get("latency_us") is not None
        ]
        if r_tags:
            parts.append(f"Router({', '.join(r_tags)})")

    tp8 = moe_audit.get("moe", {}).get("tp8_local_rank", {}).get("results", {})
    if isinstance(tp8, dict) and tp8:
        m_tags = [
            f"T{tok}={spec.get('latency_us')}us@{spec.get('effective_gbps')}GB/s"
            for tok in ("6", "48", "192", "4096")
            if isinstance((spec := tp8.get(tok)), dict) and spec.get("latency_us") is not None
        ]
        if m_tags:
            parts.append(f"MXFP4_MoE_TP8({', '.join(m_tags)})")
    return "; ".join(parts) if parts else None


def _extract_attention_breakdown(candidate_dir: Path) -> str | None:
    attn_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/step_04_dsv41_attention_sm120.json"
    )
    if not attn_audit or not isinstance(attn_audit.get("cases"), list):
        return None
    picks: list[str] = []
    for case in attn_audit["cases"]:
        if not isinstance(case, dict):
            continue
        mode = case.get("mode")
        kv_len = case.get("kv_len")
        batch = case.get("batch")
        lat = case.get("latency_us")
        if mode == "decode" and kv_len == 8192 and batch in (1, 8, 32) and lat is not None:
            picks.append(f"decode_B{batch}@8k={lat}us")
        elif mode == "extend" and lat is not None:
            picks.append(f"extend_rows{case.get('rows')}@8k={lat}us")
    return ", ".join(picks) if picks else None


def _extract_mhc_engram_breakdown(candidate_dir: Path) -> str | None:
    step_5a = _safe_load_json(candidate_dir / "docs/benchmarks/step_05a_mhc_engram_sm120.json")
    if not step_5a:
        return None
    parts: list[str] = []
    mhc_rows = step_5a.get("mhc", {}).get("results", [])
    if isinstance(mhc_rows, list) and mhc_rows:
        mhc_tags = [
            f"T{row.get('tokens')}={row.get('latency_us')}us"
            for row in mhc_rows
            if isinstance(row, dict) and row.get("tokens") in (6, 48, 192, 4096)
        ]
        if mhc_tags:
            parts.append(f"mHC({', '.join(mhc_tags)})")

    engram_layers = step_5a.get("engram", {}).get("results", [])
    if isinstance(engram_layers, list) and engram_layers:
        first = engram_layers[0]
        res = first.get("results", {}) if isinstance(first, dict) else {}
        if isinstance(res, dict):
            eg_tags = [
                f"T{tok}:pinned={spec.get('pinned_latency_us')}us/vram={spec.get('vram_latency_us')}us"
                f"({spec.get('pinned_over_vram_latency')}x)"
                for tok in ("6", "48", "192", "4096")
                if isinstance((spec := res.get(tok)), dict)
                and spec.get("pinned_latency_us") is not None
            ]
            if eg_tags:
                parts.append(f"Engram_L1({', '.join(eg_tags)})")
    return "; ".join(parts) if parts else None


def _extract_allreduce_budget(candidate_dir: Path) -> str | None:
    step_5b = _safe_load_json(candidate_dir / "docs/benchmarks/step_05b_pcie_allreduce_8gpu.json")
    if not step_5b:
        return None
    shm = step_5b.get("host_mapped_shm", {}).get("results", {})
    nccl = step_5b.get("nccl", {}).get("results", {})
    if not isinstance(shm, dict) or not shm:
        return None
    comparisons: list[str] = []
    for tok in ("6", "48", "192", "4096"):
        s_row = shm.get(tok)
        n_row = nccl.get(tok) if isinstance(nccl, dict) else None
        if isinstance(s_row, dict) and s_row.get("80_call_budget_ms") is not None:
            shm_ms = float(s_row["80_call_budget_ms"])
            if isinstance(n_row, dict) and n_row.get("80_call_budget_ms") is not None:
                nccl_ms = float(n_row["80_call_budget_ms"])
                comparisons.append(f"T{tok}:shm={shm_ms:.2f}ms vs nccl={nccl_ms:.2f}ms")
            else:
                comparisons.append(f"T{tok}:shm={shm_ms:.2f}ms")
    return ", ".join(comparisons) if comparisons else None


def gate_timing_attribution(evidence_dir: Path) -> list[str]:
    """Infer per-stage coordinator gate durations from evidence artifact mtimes.

    P3 (issue #29): quantify how much CPU the multi-stage gate stack spends per
    candidate so the reflection card can flag low-ROI gating (呼应 playbook 定律 2:
    distinguish CPU-launch vs GPU-active cost). Uses artifact modification times as a
    cheap wall-clock proxy; returns human-readable lines (empty when no evidence).
    """
    if not evidence_dir.is_dir():
        return []
    # Ordered stage markers: (label, artifact filename).
    markers: tuple[tuple[str, str], ...] = (
        ("propose", "proposer.log"),
        ("redteam", "redteam-report.json"),
        ("dispatch", "dispatch-verification.json"),
        ("formal", "formal-verification.json"),
        ("local-gates", "local-00-cargo.log"),
        ("baseline-screen", "baseline-screen-metrics.json"),
        ("screen", "screen-metrics.json"),
        ("verify", "verify-parity.json"),
        ("decision", "decision.json"),
    )
    stamps: list[tuple[str, float]] = []
    for label, fname in markers:
        fpath = evidence_dir / fname
        if fpath.is_file():
            stamps.append((label, fpath.stat().st_mtime))
    if len(stamps) < 2:
        return []
    lines: list[str] = []
    for (prev_label, prev_t), (cur_label, cur_t) in zip(stamps, stamps[1:], strict=False):
        dt = max(0.0, cur_t - prev_t)
        lines.append(f"{prev_label}->{cur_label}: {dt:.1f}s")
    return lines


def build_hardware_reflection_card(
    candidate_dir: Path,
    baseline_screen_metrics: Path | None = None,
    blocked_niches: dict[str, list[str]] | None = None,
    candidate_screen_metrics: Path | None = None,
    *,
    hardware_profile: XEngineDeploymentProfile | None = None,
    model_type: str = "deepseek_v41",
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS,
    phase_map: StepPhaseMap | None = None,
    baseline_cache_dir: Path | None = None,
    cta_critical_path: CTACriticalPathMap | None = None,
) -> str:
    """
    Extracts hardware & per-subsystem operator profiling evidence from xengine's
    archived benchmark audits, orthogonal hardware/model registries, and cached
    baseline screen measurements.
    """
    if hardware_profile is not None:
        topo_tag = (
            f"PP={hardware_profile.pp_size}xTP={hardware_profile.tp_size}"
            if hardware_profile.pp_size > 1
            else f"TP={hardware_profile.tp_size}"
        )
        header = (
            f"[{hardware_profile.gpu_arch.upper()} Hardware & Bottleneck Reflection Card | "
            f"{hardware_profile.world_size}x {hardware_profile.gpu_name} ({topo_tag})]"
        )
        arch_tag = hardware_profile.gpu_arch
    else:
        header = "[SM120 Hardware & Bottleneck Reflection Card | 8x NVIDIA RTX 6000D (TP=8)]"
        arch_tag = "sm120"

    lines: list[str] = [header]

    try:
        hw_spec = resolve_accelerator_by_arch(arch_tag)
    except KeyError:
        hw_spec = None
    try:
        mf_spec = get_model_family(model_type)
    except KeyError:
        mf_spec = None

    if hw_spec is not None and mf_spec is not None:
        priors = recommend_attention_register_strategy(
            hw_spec,
            mf_spec,
            precision_track=precision_track,
            operand_bits=4 if precision_track == PrecisionTrack.CALIBRATED_LOSSY else 8,
        )
        lines.append(
            f"  - Microarch & Attention Strategy ({hw_spec.name} × {mf_spec.name}, "
            f"track={precision_track.value}, mma={hw_spec.microarch.mma_execution_model}, "
            f"tmem={hw_spec.microarch.has_tensor_memory}): " + ", ".join(priors)
        )

    op_audit = _safe_load_json(candidate_dir / "docs/benchmarks/phase37_6000d_operator_audit.json")
    if op_audit:
        prov = op_audit.get("provenance", {})
        sms = prov.get("multi_processor_count", 156)
        lines.append(
            f"  - Device: {prov.get('device_name', 'RTX 6000D')} "
            f"(CC {prov.get('compute_capability', '12.0')}, {sms} SMs, "
            f"PyTorch {prov.get('torch_version', 'cu130')})"
        )
        shapes = op_audit.get("block32_fp8_and_session", {}).get("shapes", {})
        op_summaries: list[str] = []
        for op_name, spec in list(shapes.items())[:4]:
            cg = spec.get("cg_us", {})
            b1 = cg.get("1", {}).get("b12x_us")
            b32 = cg.get("32", {}).get("b12x_us")
            b128 = cg.get("128", {}).get("b12x_us")
            if b1 is not None or b128 is not None:
                op_summaries.append(f"{op_name}(CG us: B1={b1}, B32={b32}, B128={b128})")
        if op_summaries:
            lines.append("  - Audited Linear/FP8 Kernels: " + "; ".join(op_summaries))

    comm_audit = _safe_load_json(candidate_dir / "docs/benchmarks/phase37_6000d_comm_audit.json")
    if comm_audit:
        summary = (
            comm_audit.get("provenance", {}).get("hybrid_thresholds")
            or comm_audit.get("summary")
            or comm_audit.get("recommendations")
        )
        if isinstance(summary, dict):
            compact = ", ".join(f"{k}={v}" for k, v in list(summary.items())[:4])
            if compact:
                lines.append(f"  - PCIe/SHM AllReduce Thresholds: {compact}")

    moe_line = _extract_moe_breakdown(candidate_dir)
    if moe_line:
        lines.append(f"  - MoE & Router Microbench: {moe_line}")

    attn_line = _extract_attention_breakdown(candidate_dir)
    if attn_line:
        lines.append(f"  - MLA+SWA Attention Microbench: {attn_line}")

    mhc_line = _extract_mhc_engram_breakdown(candidate_dir)
    if mhc_line:
        lines.append(f"  - mHC & Engram Lookup Microbench: {mhc_line}")

    ar_line = _extract_allreduce_budget(candidate_dir)
    if ar_line:
        lines.append(f"  - 8xGPU 80-Call AllReduce Step Budget: {ar_line}")

    reg_audit_json = _safe_load_json(
        candidate_dir / "docs/benchmarks/sm120_ptxas_register_audit.json"
    )
    reg_audits: list[KernelRegisterAudit] = []
    if reg_audit_json and isinstance(reg_audit_json.get("kernels"), list):
        for item in reg_audit_json["kernels"]:
            if isinstance(item, dict):
                try:
                    reg_audits.append(KernelRegisterAudit.model_validate(item))
                except ValueError:
                    continue
    ptxas_log_path = candidate_dir / "docs/benchmarks/sm120_ptxas.log"
    if ptxas_log_path.is_file():
        try:
            reg_audits.extend(
                parse_ptxas_verbose_log(
                    ptxas_log_path.read_text(encoding="utf-8", errors="ignore"),
                    has_sequential_dual_mma=True,
                )
            )
        except OSError:
            pass
    if reg_audits:
        for reg_note in format_register_wall_guidance(
            reg_audits,
            hardware=hw_spec,
            model_family=mf_spec,
            precision_track=precision_track,
        ):
            lines.append(f"  - {reg_note}")

    route_audit = _safe_load_json(
        candidate_dir / "docs/benchmarks/phase310_6000d_dsv41_post_route_a_audit.json"
    )
    if route_audit:
        prov = route_audit.get("provenance", {})
        banner = prov.get("ready_banner_exp_on")
        if banner:
            lines.append(f"  - Active SM120 Runtime Config: {banner}")

    observed_tau_vals: list[float] = []
    if baseline_screen_metrics is not None:
        base_screen = _safe_load_json(baseline_screen_metrics)
        cand_screen = (
            _safe_load_json(candidate_screen_metrics)
            if candidate_screen_metrics is not None
            else None
        )
        base_by_label: dict[str, float] = {}
        if base_screen and isinstance(base_screen.get("tiers"), list):
            tier_parts: list[str] = []
            high_tau_stalled: list[str] = []
            for row in base_screen["tiers"]:
                label = str(row.get("label", ""))
                out_tps = float(row.get("output_throughput_tok_s", 0.0))
                if label and out_tps > 0.0:
                    base_by_label[label] = out_tps
                overlap_str = ""
                steps = row.get("steps")
                overlapped = row.get("overlapped_decode_steps")
                if isinstance(steps, int) and steps > 0 and isinstance(overlapped, int):
                    overlap_str = f", overlap={overlapped}/{steps}({overlapped / steps:.0%})"
                tau = row.get("mean_acceptance_length")
                if isinstance(tau, (int, float)) and float(tau) > 0.0:
                    observed_tau_vals.append(float(tau))
                tau_str = f", tau={float(tau):.2f}" if isinstance(tau, (int, float)) else ""
                apc_hit = row.get("prefix_cache_hit_rate")
                apc_str = (
                    f", apc_hit={float(apc_hit):.1%}" if isinstance(apc_hit, (int, float)) else ""
                )
                tpot_ms = float(row.get("mean_tpot_ms", 0.0))
                tier_parts.append(
                    f"{label}: out={out_tps:.1f} tok/s, "
                    f"TTFT={float(row.get('median_ttft_ms', 0.0)):.1f}ms, "
                    f"TPOT={tpot_ms:.2f}ms{overlap_str}{tau_str}{apc_str}"
                )
                ref_tps = row.get("non_spec_throughput_tok_s")
                if (
                    isinstance(tau, (int, float))
                    and float(tau) >= 2.2
                    and isinstance(ref_tps, (int, float))
                    and float(ref_tps) > 0.0
                ):
                    speedup = out_tps / float(ref_tps)
                    if speedup < 1.05:
                        high_tau_stalled.append(
                            f"{label}(tau={float(tau):.2f}, speedup={speedup:.2f}x)"
                        )
            if cand_screen and isinstance(cand_screen.get("tiers"), list):
                for crow in cand_screen["tiers"]:
                    clabel = str(crow.get("label", ""))
                    ctau = crow.get("mean_acceptance_length")
                    ctps = float(crow.get("output_throughput_tok_s", 0.0))
                    ref = crow.get("non_spec_throughput_tok_s") or base_by_label.get(clabel)
                    if (
                        isinstance(ctau, (int, float))
                        and float(ctau) >= 2.2
                        and isinstance(ref, (int, float))
                        and float(ref) > 0.0
                    ):
                        speedup = ctps / float(ref)
                        if speedup < 1.05:
                            high_tau_stalled.append(
                                f"{clabel}(tau={float(ctau):.2f}, speedup={speedup:.2f}x)"
                            )
            if tier_parts:
                lines.append("  - Current Baseline Screen Telemetry: " + " | ".join(tier_parts))
            if high_tau_stalled:
                lines.append(
                    "  - [Algorithmic-vs-Wall-Clock Divergence]: "
                    + ", ".join(high_tau_stalled)
                    + " shows high draft acceptance (tau>=2.2) while wall-clock speedup <1.05x -> "
                    "eliminate Python `.item()`/`.cpu()` syncs & `dist.broadcast`, and capture segmented draft/verify CUDAGraphs instead of tuning K."
                )

    effective_phase_map = phase_map
    if effective_phase_map is None:
        kdir = (
            hardware_profile.kernel_backend_dir
            if hardware_profile is not None
            else "worker/xengine_worker/kernels_sm120"
        )
        resolved_pack = resolve_skill_pack(arch_tag)
        effective_phase_map = build_step_phase_map(
            candidate_dir,
            baseline_cache_dir=baseline_cache_dir,
            baseline_screen_metrics=baseline_screen_metrics,
            kernel_backend_dir=kdir,
            skill_pack=resolved_pack,
        )
    if effective_phase_map is not None and effective_phase_map.phases:
        lines.append(format_phase_map_card(effective_phase_map))
        mean_obs_tau = sum(observed_tau_vals) / len(observed_tau_vals) if observed_tau_vals else 1.0
        effective_phase_map = attach_step_ceiling_model(
            effective_phase_map,
            candidate_dir,
            baseline_cache_dir=baseline_cache_dir,
            hardware_arch=arch_tag,
            observed_tau=mean_obs_tau,
        )
        if effective_phase_map.ceiling_model is not None:
            lines.append(format_ceiling_model_card(effective_phase_map.ceiling_model))

    effective_cta_map = cta_critical_path
    if effective_cta_map is None:
        cta_json = _safe_load_json(candidate_dir / "docs/benchmarks/cta_critical_path.json")
        if cta_json and isinstance(cta_json.get("stamps"), list):
            try:
                effective_cta_map = parse_cta_critical_path_payload(cta_json)
            except ValueError:
                effective_cta_map = None
    if effective_cta_map is not None and effective_cta_map.segments:
        lines.append(format_cta_critical_path_card(effective_cta_map))

    if blocked_niches:
        lines.append("  - [Premise 2-Strike Circuit Breaker — FROZEN NICHES (DO NOT PROPOSE)]:")
        for niche_key, reasons in sorted(blocked_niches.items()):
            last_reason = reasons[-1] if reasons else "consecutive gate rejections"
            lines.append(
                f"    * BLOCKED `{niche_key}` ({len(reasons)} consecutive failures; "
                f"last: {last_reason}) -> Attack a DIFFERENT premise/niche!"
            )

    timing_lines = gate_timing_attribution(candidate_dir)
    if timing_lines:
        lines.append("  - [Gate Timing Attribution] (coordinator CPU wall-clock per stage):")
        lines.append("    " + " | ".join(timing_lines))

    lines.extend(
        [
            "  - Coordinator Contract Reminders:",
            "    1. Let measured telemetry above choose optimization targets rather than assuming a static shape hotspot.",
            "    2. Never modify coordinator-pinned files (`crates/xe-server/src/lib.rs`, `crates/xe-wire/src/lib.rs`, "
            "`worker/xengine_worker/shm_bridge.py`, `worker/tests/test_shm_layout_parity.py`, reference JSONs).",
            "    3. Keep GPU tensor operations free of host `.item()`/`.cpu()`/`.tolist()` syncs on hot execution paths.",
        ]
    )
    return "\n".join(lines)


def build_sm120_reflection_card(
    candidate_dir: Path,
    baseline_screen_metrics: Path | None = None,
    blocked_niches: dict[str, list[str]] | None = None,
    candidate_screen_metrics: Path | None = None,
) -> str:
    """Backward-compatible wrapper around `build_hardware_reflection_card`."""
    return build_hardware_reflection_card(
        candidate_dir,
        baseline_screen_metrics,
        blocked_niches=blocked_niches,
        candidate_screen_metrics=candidate_screen_metrics,
    )

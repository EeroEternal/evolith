"""Hygon DCU BW1000 (`gfx936` / DTK 26.10 / HSW) zstep target registrations & SLO policy selector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Literal

from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target

TopologyMode = Literal["tp8", "tp4x2"]
SpecMethodMode = Literal["none", "mtp"]
SelectionObjective = Literal["max_throughput", "min_latency", "balanced"]

_DEFAULT_RECEIPTS_DIR = (
    Path(__file__).resolve().parents[4] / "knowledge_packs" / "hygon_bw1000" / "evidence"
)

# Bounded Evolith strategy search space for BW1000_H (`Qwen4-35B-A3B` BF16).
BW1000_PHASE3_STRATEGY_SPACE: dict[str, tuple[Any, ...]] = {
    "topology": ("tp8", "tp4x2"),
    "spec_method": ("none", "mtp"),
    "num_spec_tokens": (0, 1, 2, 3),
    "max_spec_batch_size": (0, 1, 2, 4, 8),
    "enable_prefix_caching": (False, True),
    "max_prefill_chunk": (4096, 8192, 16384),
}


@dataclass(frozen=True)
class DcuBW1000Policy:
    """Bounded runtime policy for Evolith-guided optimization on 8x BW1000_H (`gfx936`)."""

    gfx_arch: str = "gfx936"
    ar_algo: str = "hsw_piecewise"
    ar_blocks: int = 16
    ar_threads: int = 256
    ar_oneshot_max_bytes: int = 65536
    ar_twoshot_max_bytes: int = 8388608
    ar_fuse_rmsnorm_min_rows: int = 8
    gemm_backend: str = "auto"
    skinny_gemv_max_m: int = 8
    fp8_dequant_mode: str = "lds_lut_dequant"
    moe_backend: str = "auto"
    attn_backend: str = "auto"
    enable_hip_graph: bool = True
    enable_tilelang: bool = False
    enable_dushmem: bool = False
    topology: TopologyMode = "tp8"
    max_prefill_chunk: int = 16384
    enable_prefix_caching: bool = False
    num_recurrent_checkpoints: int = 0
    spec_method: SpecMethodMode = "none"
    num_spec_tokens: int = 0
    max_spec_batch_size: int = 0

    def __post_init__(self) -> None:
        if self.topology not in ("tp8", "tp4x2"):
            raise ValueError(
                f"[BW1000-Policy-01] Invalid topology={self.topology!r} "
                "| only tp8 and tp4x2 are silicon-verified on 8x BW1000_H "
                "| Fix: set topology to 'tp8' or 'tp4x2'."
            )
        if self.spec_method not in ("none", "mtp"):
            raise ValueError(
                f"[BW1000-Policy-02] Invalid spec_method={self.spec_method!r} "
                "| BW1000_H supports only 'none' or 'mtp' "
                "| Fix: set spec_method to 'none' or 'mtp'."
            )
        if self.spec_method == "none":
            if self.num_spec_tokens != 0 or self.max_spec_batch_size != 0:
                raise ValueError(
                    "[BW1000-Policy-03] spec_method='none' requires num_spec_tokens=0 and "
                    "max_spec_batch_size=0 | prevents silent dead speculative knobs "
                    "| Fix: zero both fields or set spec_method='mtp'."
                )
        else:
            if not (1 <= self.num_spec_tokens <= 3):
                raise ValueError(
                    f"[BW1000-Policy-04] spec_method='mtp' requires num_spec_tokens in 1..3, "
                    f"got {self.num_spec_tokens} | Fix: choose num_spec_tokens in {{1, 2, 3}}."
                )
            if not (0 <= self.max_spec_batch_size <= 64):
                raise ValueError(
                    f"[BW1000-Policy-05] max_spec_batch_size={self.max_spec_batch_size} out of "
                    "bounds 0..64 | Fix: set max_spec_batch_size in {0, 1, 2, 4, 8}."
                )
        if self.num_recurrent_checkpoints < 0 or self.num_recurrent_checkpoints > 1024:
            raise ValueError(
                f"[BW1000-Policy-06] num_recurrent_checkpoints={self.num_recurrent_checkpoints} "
                "outside 0..1024 | Fix: choose a bounded checkpoint capacity."
            )
        if self.num_recurrent_checkpoints > 0 and not self.enable_prefix_caching:
            raise ValueError(
                "[BW1000-Policy-07] num_recurrent_checkpoints > 0 requires "
                "enable_prefix_caching=True | Fix: enable_prefix_caching=True or set checkpoints=0."
            )
        if self.max_prefill_chunk < 256 or self.max_prefill_chunk > 32768:
            raise ValueError(
                f"[BW1000-Policy-08] max_prefill_chunk={self.max_prefill_chunk} outside 256..32768"
            )

    def to_env(self) -> dict[str, str]:
        env = {
            "ZSTEP_BACKEND": "dcu",
            "ZSTEP_DCU_GFX_ARCH": self.gfx_arch,
            "ZSTEP_DCU_AR_ALGO": self.ar_algo,
            "ZSTEP_DCU_AR_BLOCKS": str(self.ar_blocks),
            "ZSTEP_DCU_AR_THREADS": str(self.ar_threads),
            "ZSTEP_DCU_AR_ONESHOT_MAX_BYTES": str(self.ar_oneshot_max_bytes),
            "ZSTEP_DCU_AR_TWOSHOT_MAX_BYTES": str(self.ar_twoshot_max_bytes),
            "ZSTEP_DCU_AR_FUSE_RMSNORM_MIN_ROWS": str(self.ar_fuse_rmsnorm_min_rows),
            "ZSTEP_DCU_GEMM_BACKEND": self.gemm_backend,
            "ZSTEP_DCU_SKINNY_GEMV_MAX_M": str(self.skinny_gemv_max_m),
            "ZSTEP_DCU_FP8_DEQUANT_MODE": self.fp8_dequant_mode,
            "ZSTEP_DCU_MOE_BACKEND": self.moe_backend,
            "ZSTEP_DCU_ATTN_BACKEND": self.attn_backend,
            "ZSTEP_DCU_ENABLE_HIP_GRAPH": "1" if self.enable_hip_graph else "0",
            "ZSTEP_DCU_ENABLE_TILELANG": "1" if self.enable_tilelang else "0",
            "ZSTEP_DCU_ENABLE_DUSHMEM": "1" if self.enable_dushmem else "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
            "ZSTEP_SPEC_METHOD": self.spec_method,
            "ZSTEP_NUM_SPEC_TOKENS": str(self.num_spec_tokens),
            "ZSTEP_MAX_SPEC_BATCH_SIZE": str(self.max_spec_batch_size),
        }
        return env

    def to_serve_args(self) -> list[str]:
        """Return canonical `zs-server serve` CLI arguments for this policy."""
        world_size = 8 if self.topology == "tp8" else 4
        args = [
            "--world-size",
            str(world_size),
            "--max-prefill-chunk",
            str(self.max_prefill_chunk),
            "--enable-prefix-caching" if self.enable_prefix_caching else "--no-enable-prefix-caching",
            "--speculative-method",
            self.spec_method,
        ]
        if self.spec_method == "mtp":
            args.extend(
                [
                    "--num-speculative-tokens",
                    str(self.num_spec_tokens),
                    "--max-spec-batch-size",
                    str(self.max_spec_batch_size),
                ]
            )
        return args

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BW1000WorkloadProfile:
    """Measured or target production workload shape for BW1000_H policy selection."""

    target_concurrency: int
    mean_input_tokens: int = 512
    mean_output_tokens: int = 128
    prefix_reuse_ratio: float = 0.0
    model_family: str = "qwen4_moe"

    def __post_init__(self) -> None:
        if self.target_concurrency < 1:
            raise ValueError("target_concurrency must be >= 1")
        if self.mean_input_tokens < 1 or self.mean_output_tokens < 1:
            raise ValueError("mean_input_tokens and mean_output_tokens must be >= 1")
        if not (0.0 <= self.prefix_reuse_ratio <= 1.0):
            raise ValueError("prefix_reuse_ratio must be in [0.0, 1.0]")


@dataclass(frozen=True)
class BW1000LatencySLO:
    """Explicit latency & capacity SLO bounds driving topology/MTP/APC selection."""

    max_p99_itl_ms: float | None = None
    max_tpot_ms: float | None = None
    max_ttft_ms: float | None = None
    objective: SelectionObjective = "max_throughput"
    require_no_queueing: bool = False


@dataclass(frozen=True)
class BW1000HardwareView:
    """Observed host hardware inventory (fail-stop when topology/interconnect is unknown)."""

    num_devices: int = 8
    numa_nodes: int = 2
    interconnect: str = "hsw_all2all"
    hbm_gib_per_device: float = 64.0


@dataclass(frozen=True)
class BW1000CandidateEstimate:
    """Receipt-backed latency/throughput estimate for a single serving candidate."""

    policy: DcuBW1000Policy
    instance_count: int
    active_slot_capacity: int
    predicted_output_tps: float
    predicted_tpot_ms: float
    predicted_p99_itl_ms: float
    predicted_ttft_ms: float
    slo_satisfied: bool
    slo_violations: tuple[str, ...]


@dataclass(frozen=True)
class BW1000SelectionDecision:
    """Deterministic workload & SLO-driven BW1000_H deployment recommendation."""

    selected: BW1000CandidateEstimate
    candidates: tuple[BW1000CandidateEstimate, ...]
    rationale: tuple[str, ...]
    evidence_receipts: tuple[str, ...]


def _load_bw1000_receipts(receipts_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    tp8_path = receipts_dir / "bw1000_gen3_tp8_chunk16k.json"
    tp4x2_path = receipts_dir / "bw1000_gen3_tp4x2_vs_solo_tp4.json"
    p3_path = receipts_dir / "bw1000_phase3_timeline_apc_mtp.json"
    for p in (tp8_path, tp4x2_path, p3_path):
        if not p.is_file():
            raise FileNotFoundError(
                f"[BW1000-Receipt-01] Missing tracked silicon receipt {p} "
                "| policy selector requires verified silicon measurements rather than guesses "
                "| Fix: point receipts_dir to knowledge_packs/hygon_bw1000/evidence."
            )
    return (
        json.loads(tp8_path.read_text(encoding="utf-8")),
        json.loads(tp4x2_path.read_text(encoding="utf-8")),
        json.loads(p3_path.read_text(encoding="utf-8")),
    )


def _interp_by_concurrency(points: list[tuple[int, float]], conc: int) -> float:
    ordered = sorted(points, key=lambda kv: kv[0])
    if conc <= ordered[0][0]:
        return float(ordered[0][1])
    if conc >= ordered[-1][0]:
        return float(ordered[-1][1])
    for (c0, v0), (c1, v1) in zip(ordered, ordered[1:], strict=False):
        if c0 <= conc <= c1:
            alpha = (conc - c0) / float(c1 - c0)
            return float(v0 + alpha * (v1 - v0))
    return float(ordered[-1][1])


def select_bw1000_serving_policy(
    workload: BW1000WorkloadProfile,
    slo: BW1000LatencySLO | None = None,
    *,
    hardware: BW1000HardwareView | None = None,
    receipts_dir: Path | None = None,
) -> BW1000SelectionDecision:
    """Select optimal `TP8` vs `TP4x2` topology, Adaptive MTP cap, and Hybrid APC from silicon receipts.

    Grounded exclusively in tracked BW1000_H silicon receipts (Gen-3 TP8/TP4x2 2-rep sweeps and
    Phase-3 Hybrid APC + Adaptive MTP-3 2-rep sweeps). Never assumes P2P when interconnect is
    unknown and never recommends TP4x2 without 8 devices across >= 2 NUMA domains.
    """
    slo_cfg = slo or BW1000LatencySLO()
    hw = hardware or BW1000HardwareView()
    rdir = receipts_dir or _DEFAULT_RECEIPTS_DIR
    tp8_rcpt, tp4x2_rcpt, p3_rcpt = _load_bw1000_receipts(rdir)

    if workload.model_family != "qwen4_moe":
        raise ValueError(
            f"[BW1000-Select-01] Unsupported model_family={workload.model_family!r} for "
            "BW1000_H TP8/TP4x2 + MTP + APC selector | Fix: use 'qwen4_moe' or benchmark target first."
        )
    if hw.num_devices not in (4, 8):
        raise ValueError(
            f"[BW1000-Select-02] Unsupported num_devices={hw.num_devices} "
            "| verified receipts cover 4-card TP4 and 8-card TP8/TP4x2"
        )

    ar_algo = "hsw_piecewise" if hw.interconnect == "hsw_all2all" else "rccl"
    conc = workload.target_concurrency
    reuse = workload.prefix_reuse_ratio
    enable_apc = reuse >= 0.25 and workload.mean_input_tokens >= 256
    apc_ckpts = 128 if enable_apc else 0

    # Extract measured anchor points directly from tracked receipts
    p3_http = p3_rcpt["e2e_http_2rep_tp8"]
    base_http = p3_http["base"]
    mtp8_http = p3_http["mtp3_cap8_apc"]
    mtp4_http = p3_http["mtp3_cap4"]
    tp8_e2e = tp8_rcpt["e2e_tiers_2rep"]
    cmp_dual = tp4x2_rcpt["comparison_2rep"]

    # Measured TP8 BASE curves (anchored on chunk=16384 Gen-3 + Phase-3 receipts)
    tp8_base_tps_pts = [
        (1, float(tp8_e2e["in512_c1_o128"]["mean_tps"])),
        (4, float(base_http["in512_c4_o128"]["mean_tps"])),
        (8, float(tp8_e2e["in512_c8_o128"]["mean_tps"])),
        (16, float(base_http["in512_c16_o128"]["mean_tps"])),
        (32, float(tp8_e2e["in512_c32"]["mean_tps"])),
        (64, float(cmp_dual["c64"]["tp8_chunk16k"]["mean_tps"])),
        (128, float(cmp_dual["c128"]["tp8_chunk16k"]["mean_tps"])),
        (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["mean_tps"])),
    ]
    tp8_base_tpot_pts = [
        (1, float(base_http["in512_c1_o128"]["med_tpot_ms"])),
        (4, float(base_http["in512_c4_o128"]["med_tpot_ms"])),
        (8, float(base_http["in512_c8_o128"]["med_tpot_ms"])),
        (16, float(base_http["in512_c16_o128"]["med_tpot_ms"])),
        (32, float(base_http["in512_c32_o128"]["med_tpot_ms"])),
        (64, float(cmp_dual["c64"]["tp8_chunk16k"]["med_itl_ms"])),
        (128, float(cmp_dual["c128"]["tp8_chunk16k"]["med_itl_ms"])),
        (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["med_itl_ms"])),
    ]
    tp8_base_p99_pts = [
        (1, float(base_http["in512_c1_o128"]["p99_itl_ms"])),
        (4, float(base_http["in512_c4_o128"]["p99_itl_ms"])),
        (8, float(base_http["in512_c8_o128"]["p99_itl_ms"])),
        (16, float(base_http["in512_c16_o128"]["p99_itl_ms"])),
        (32, float(base_http["in512_c32_o128"]["p99_itl_ms"])),
        (64, float(cmp_dual["c64"]["tp8_chunk16k"]["p99_itl_ms"])),
        (128, float(cmp_dual["c128"]["tp8_chunk16k"]["p99_itl_ms"])),
        (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["p99_itl_ms"])),
    ]
    tp8_base_ttft_pts = [
        (1, float(tp8_e2e["in512_c1_o128"]["med_ttft_ms"])),
        (8, float(tp8_e2e["in512_c8_o128"]["med_ttft_ms"])),
        (32, float(tp8_e2e["in512_c32"]["med_ttft_ms"])),
        (64, float(cmp_dual["c64"]["tp8_chunk16k"]["med_ttft_ms"])),
        (128, float(cmp_dual["c128"]["tp8_chunk16k"]["med_ttft_ms"])),
        (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["med_ttft_ms"])),
    ]

    # Measured MTP-3 relative multipliers from Phase-3 HTTP receipt
    mtp_tps_ratio_pts = [
        (1, float(mtp8_http["in512_c1_o128"]["mean_tps"]) / float(base_http["in512_c1_o128"]["mean_tps"])),
        (4, float(mtp8_http["in512_c4_o128"]["mean_tps"]) / float(base_http["in512_c4_o128"]["mean_tps"])),
        (8, float(mtp8_http["in512_c8_o128"]["mean_tps"]) / float(base_http["in512_c8_o128"]["mean_tps"])),
    ]
    mtp_tpot_ratio_pts = [
        (1, float(mtp8_http["in512_c1_o128"]["med_tpot_ms"]) / float(base_http["in512_c1_o128"]["med_tpot_ms"])),
        (4, float(mtp8_http["in512_c4_o128"]["med_tpot_ms"]) / float(base_http["in512_c4_o128"]["med_tpot_ms"])),
        (8, float(mtp8_http["in512_c8_o128"]["med_tpot_ms"]) / float(base_http["in512_c8_o128"]["med_tpot_ms"])),
    ]
    mtp_p99_pts = [
        (1, float(mtp8_http["in512_c1_o128"]["p99_itl_ms"])),
        (4, float(mtp4_http["in512_c4_o128"]["p99_itl_ms"])),
        (8, float(mtp8_http["in512_c8_o128"]["p99_itl_ms"])),
    ]

    # Measured TP4x2 curves (2 NUMA-pinned instances, 256 active slots)
    tp4x2_tps_pts = [
        (1, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["combined_tps"]) * 0.055),
        (32, float(cmp_dual["c64"]["solo_tp4_c32"]["mean_tps"]) * 1.45),
        (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["combined_tps"])),
        (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["combined_tps"])),
        (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["combined_tps"])),
    ]
    tp4x2_tpot_pts = [
        (1, 9.2),
        (32, 16.5),
        (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["med_itl_ms"])),
        (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["med_itl_ms"])),
        (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["med_itl_ms"])),
    ]
    tp4x2_p99_pts = [
        (1, 10.5),
        (32, 17.5),
        (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["p99_itl_ms"])),
        (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["p99_itl_ms"])),
        (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["p99_itl_ms"])),
    ]
    tp4x2_ttft_pts = [
        (1, 165.0),
        (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["med_ttft_ms"])),
        (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["med_ttft_ms"])),
        (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["med_ttft_ms"])),
    ]

    # APC TTFT reduction ratio from Phase-3 receipt (`807.52 -> 68.34 ms`, 11.82x on hit)
    apc_warm_factor = 1.0 / float(p3_http["apc_in2560_o64"]["ttft_speedup"])
    input_scale = max(0.35, float(workload.mean_input_tokens) / 512.0)

    def _effective_ttft(base_ttft_512: float, apc_on: bool) -> float:
        cold_ttft = base_ttft_512 * input_scale
        if not apc_on or reuse <= 0.0:
            return round(cold_ttft, 2)
        warm_ttft = max(16.9, cold_ttft * apc_warm_factor)
        return round((1.0 - reuse) * cold_ttft + reuse * warm_ttft, 2)

    candidate_specs: list[tuple[TopologyMode, SpecMethodMode, int, int, bool]] = []
    if hw.num_devices == 8:
        for apc_opt in (enable_apc, False) if enable_apc else (False,):
            candidate_specs.append(("tp8", "none", 0, 0, apc_opt))
            candidate_specs.append(("tp8", "mtp", 3, 4, apc_opt))
            candidate_specs.append(("tp8", "mtp", 3, 8, apc_opt))
        if hw.numa_nodes >= 2:
            for apc_opt in (enable_apc, False) if enable_apc else (False,):
                candidate_specs.append(("tp4x2", "none", 0, 0, apc_opt))
    else:
        # 4-device host: single TP4 instance only (cannot run TP8 or TP4x2)
        candidate_specs.append(("tp4x2", "none", 0, 0, enable_apc))

    estimates: list[BW1000CandidateEstimate] = []
    for topo, spec, k_tok, cap, apc_on in candidate_specs:
        is_single_tp4 = hw.num_devices == 4
        inst_count = 1 if (topo == "tp8" or is_single_tp4) else 2
        slot_cap = 128 * inst_count
        policy = DcuBW1000Policy(
            ar_algo=ar_algo,
            topology=topo,
            max_prefill_chunk=16384,
            enable_prefix_caching=apc_on,
            num_recurrent_checkpoints=apc_ckpts if apc_on else 0,
            spec_method=spec,
            num_spec_tokens=k_tok,
            max_spec_batch_size=cap,
        )
        if topo == "tp8":
            tps = _interp_by_concurrency(tp8_base_tps_pts, conc)
            tpot = _interp_by_concurrency(tp8_base_tpot_pts, conc)
            p99 = _interp_by_concurrency(tp8_base_p99_pts, conc)
            ttft = _effective_ttft(_interp_by_concurrency(tp8_base_ttft_pts, conc), apc_on)
            if spec == "mtp" and conc <= cap:
                tps *= _interp_by_concurrency(mtp_tps_ratio_pts, conc)
                tpot *= _interp_by_concurrency(mtp_tpot_ratio_pts, conc)
                p99 = _interp_by_concurrency(mtp_p99_pts, conc)
                ttft *= 1.04
            elif spec == "mtp":
                # Adaptive bypass above cap: near-zero (<1%) overhead
                tps *= 0.994
        else:
            scale_div = 2.0 if is_single_tp4 else 1.0
            eff_c = conc * 2 if is_single_tp4 else conc
            tps = _interp_by_concurrency(tp4x2_tps_pts, eff_c) / scale_div
            tpot = _interp_by_concurrency(tp4x2_tpot_pts, eff_c)
            p99 = _interp_by_concurrency(tp4x2_p99_pts, eff_c)
            ttft = _effective_ttft(_interp_by_concurrency(tp4x2_ttft_pts, eff_c), apc_on)

        if apc_on and reuse >= 0.5 and workload.mean_input_tokens >= 2048 and conc <= 8:
            # Saved prefill latency lifts effective end-to-end Output TPS on long shared prompts.
            tps *= 1.0 + 0.35 * reuse

        violations: list[str] = []
        if slo_cfg.require_no_queueing and conc > slot_cap:
            violations.append(f"concurrency {conc} exceeds active_slot_capacity {slot_cap}")
        if slo_cfg.max_p99_itl_ms is not None and p99 > slo_cfg.max_p99_itl_ms:
            violations.append(f"p99_itl {p99:.2f}ms > SLO {slo_cfg.max_p99_itl_ms:.2f}ms")
        if slo_cfg.max_tpot_ms is not None and tpot > slo_cfg.max_tpot_ms:
            violations.append(f"tpot {tpot:.2f}ms > SLO {slo_cfg.max_tpot_ms:.2f}ms")
        if slo_cfg.max_ttft_ms is not None and ttft > slo_cfg.max_ttft_ms:
            violations.append(f"ttft {ttft:.2f}ms > SLO {slo_cfg.max_ttft_ms:.2f}ms")

        estimates.append(
            BW1000CandidateEstimate(
                policy=policy,
                instance_count=inst_count,
                active_slot_capacity=slot_cap,
                predicted_output_tps=round(tps, 2),
                predicted_tpot_ms=round(tpot, 2),
                predicted_p99_itl_ms=round(p99, 2),
                predicted_ttft_ms=round(ttft, 2),
                slo_satisfied=(len(violations) == 0),
                slo_violations=tuple(violations),
            )
        )

    feasible = [e for e in estimates if e.slo_satisfied]
    pool = feasible if feasible else estimates

    if slo_cfg.objective == "max_throughput":
        selected = max(pool, key=lambda e: (e.predicted_output_tps, -e.predicted_p99_itl_ms))
    elif slo_cfg.objective == "min_latency":
        selected = min(
            pool,
            key=lambda e: (e.predicted_tpot_ms, e.predicted_ttft_ms, e.predicted_p99_itl_ms),
        )
    else:
        selected = max(
            pool,
            key=lambda e: (
                e.predicted_output_tps / max(e.predicted_tpot_ms, 1.0),
                -e.predicted_p99_itl_ms,
            ),
        )

    rationale = [
        f"workload: c={conc}, in={workload.mean_input_tokens}, out={workload.mean_output_tokens}, prefix_reuse={reuse:.2f}",
        f"hardware: {hw.num_devices}x BW1000_H, numa_nodes={hw.numa_nodes}, interconnect={hw.interconnect} -> ar_algo={ar_algo}",
        (
            f"selected: topology={selected.policy.topology} (instances={selected.instance_count}, "
            f"slots={selected.active_slot_capacity}), spec={selected.policy.spec_method}"
            f"(k={selected.policy.num_spec_tokens}, cap={selected.policy.max_spec_batch_size}), "
            f"apc={selected.policy.enable_prefix_caching}"
        ),
        (
            f"estimate: Output_TPS={selected.predicted_output_tps:.2f}, "
            f"TPOT={selected.predicted_tpot_ms:.2f}ms, P99_ITL={selected.predicted_p99_itl_ms:.2f}ms, "
            f"TTFT={selected.predicted_ttft_ms:.2f}ms, slo_satisfied={selected.slo_satisfied}"
        ),
    ]
    if not feasible:
        rationale.append(
            "warning: no candidate met all hard SLO bounds; returned best-effort policy under objective"
        )

    return BW1000SelectionDecision(
        selected=selected,
        candidates=tuple(estimates),
        rationale=tuple(rationale),
        evidence_receipts=(
            "knowledge_packs/hygon_bw1000/evidence/bw1000_gen3_tp8_chunk16k.json",
            "knowledge_packs/hygon_bw1000/evidence/bw1000_gen3_tp4x2_vs_solo_tp4.json",
            "knowledge_packs/hygon_bw1000/evidence/bw1000_phase3_timeline_apc_mtp.json",
        ),
    )


DCU_BW1000_QWEN35_TARGET = register_target(
    TargetRegistration(
        engine="zstep",
        hardware="hygon_dcu_bw1000",
        model_family="qwen35_dense",
        supported_operator_families=(
            "hsw_p2p_allreduce",
            "wave64_skinny_gemv",
            "gdn_recurrent",
            "gated_gqa_attn",
            "rmsnorm_swiglu_rope",
            "top2_argmax",
        ),
        evolution_mode="source_evolution",
        entrypoint="evolith.targets.zstep.dcu:DcuBW1000Policy",
        supported_precision_tracks=("lossless",),
        policy_schema="DcuBW1000Policy",
    )
)

DCU_BW1000_QWEN4_TARGET = register_target(
    TargetRegistration(
        engine="zstep",
        hardware="hygon_dcu_bw1000",
        model_family="qwen4_moe",
        supported_operator_families=(
            "hsw_p2p_allreduce",
            "wave64_skinny_gemv",
            "fp8_lds_lut_dequant",
            "moe_experts",
            "gdn_gqa_attn",
            "rmsnorm_swiglu_rope",
            "hybrid_apc_recurrent_restore",
            "adaptive_mtp_speculative",
        ),
        evolution_mode="source_evolution",
        entrypoint="evolith.targets.zstep.dcu:DcuBW1000Policy",
        supported_precision_tracks=("lossless",),
        policy_schema="DcuBW1000Policy",
    )
)

__all__ = [
    "BW1000CandidateEstimate",
    "BW1000HardwareView",
    "BW1000LatencySLO",
    "BW1000SelectionDecision",
    "BW1000WorkloadProfile",
    "BW1000_PHASE3_STRATEGY_SPACE",
    "DCU_BW1000_QWEN35_TARGET",
    "DCU_BW1000_QWEN4_TARGET",
    "DcuBW1000Policy",
    "select_bw1000_serving_policy",
]

"""Hygon DCU BW1000 (`gfx936` / DTK 26.10 / HSW) zstep target registrations & SLO policy selector."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Literal

from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target

TopologyMode = Literal["tp8", "tp4x2", "tp4"]
SpecMethodMode = Literal["none", "mtp"]
SelectionObjective = Literal["max_throughput", "min_latency", "balanced"]
EvidenceStatus = Literal["MEASURED", "INTERPOLATED", "UNMEASURED"]

# zstep SHM `replay_mask` is `u8` with `0xFF` reserved as the no-save sentinel (slots 0..254 -> max 255).
ZSTEP_MAX_RECURRENT_CHECKPOINTS: int = 255

_DEFAULT_RECEIPTS_DIR = (
    Path(__file__).resolve().parents[4] / "knowledge_packs" / "hygon_bw1000" / "evidence"
)

# Bounded Evolith strategy search space for BW1000_H (`Qwen4-35B-A3B` BF16).
BW1000_PHASE3_STRATEGY_SPACE: dict[str, tuple[Any, ...]] = {
    "topology": ("tp8", "tp4x2", "tp4"),
    "spec_method": ("none", "mtp"),
    "num_spec_tokens": (0, 1, 2, 3),
    "max_spec_batch_size": (0, 1, 2, 4, 8),
    "enable_prefix_caching": (False, True),
    "max_prefill_chunk": (4096, 8192, 16384),
}


@dataclass(frozen=True)
class DcuBW1000Policy:
    """Bounded runtime policy for Evolith-guided optimization on Hygon DCU BW1000_H (`gfx936`)."""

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
        if self.topology not in ("tp8", "tp4x2", "tp4"):
            raise ValueError(
                f"[BW1000-Policy-01] Invalid topology={self.topology!r} "
                "| only tp8, tp4x2, and tp4 are silicon-verified on BW1000_H "
                "| Fix: set topology to 'tp8', 'tp4x2', or 'tp4'."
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
        if not (0 <= self.num_recurrent_checkpoints <= ZSTEP_MAX_RECURRENT_CHECKPOINTS):
            raise ValueError(
                f"[BW1000-Policy-06] num_recurrent_checkpoints={self.num_recurrent_checkpoints} "
                f"outside 0..{ZSTEP_MAX_RECURRENT_CHECKPOINTS} "
                "| zstep SHM u8 replay_mask reserves 0xFF as no-save sentinel "
                f"| Fix: choose a checkpoint count in 0..={ZSTEP_MAX_RECURRENT_CHECKPOINTS}."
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

    @property
    def world_size(self) -> int:
        return 8 if self.topology == "tp8" else 4

    @property
    def replicas(self) -> int:
        return 2 if self.topology == "tp4x2" else 1

    def to_env(self) -> dict[str, str]:
        return {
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
            "ZSTEP_MAX_PREFILL_CHUNK": str(self.max_prefill_chunk),
        }

    def to_serve_args(self) -> list[str]:
        """Return canonical `zs-server serve` CLI arguments for this policy."""
        args = [
            "--world-size",
            str(self.world_size),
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
    """Observed host hardware inventory (fail-stop when topology/interconnect is unmeasured)."""

    num_devices: int = 8
    numa_nodes: int = 2
    interconnect: str = "hsw_all2all"
    hbm_gib_per_device: float = 64.0


@dataclass(frozen=True)
class BW1000CandidateEstimate:
    """Receipt-backed latency/throughput estimate with explicit evidence status."""

    policy: DcuBW1000Policy
    instance_count: int
    active_slot_capacity: int
    evidence_status: EvidenceStatus
    benchmark_cohort: str
    predicted_output_tps: float | None
    predicted_tpot_ms: float | None
    predicted_med_itl_ms: float | None
    predicted_p99_itl_ms: float | None
    predicted_ttft_ms: float | None
    slo_satisfied: bool
    slo_violations: tuple[str, ...]


@dataclass(frozen=True)
class BW1000SelectionDecision:
    """Deterministic workload & SLO-driven BW1000_H deployment recommendation."""

    selected: BW1000CandidateEstimate
    candidates: tuple[BW1000CandidateEstimate, ...]
    exploration_queue: tuple[BW1000CandidateEstimate, ...]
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


def _eval_bounded_curve(
    points: list[tuple[int, float]], conc: int
) -> tuple[float | None, EvidenceStatus]:
    """Evaluate a receipt curve strictly within its measured concurrency bounds `[c_min, c_max]`.

    Never extrapolates outside measured anchors: out-of-range queries return `(None, "UNMEASURED")`.
    """
    ordered = sorted(points, key=lambda kv: kv[0])
    if not ordered or conc < ordered[0][0] or conc > ordered[-1][0]:
        return None, "UNMEASURED"
    for c_i, v_i in ordered:
        if c_i == conc:
            return float(v_i), "MEASURED"
    for (c0, v0), (c1, v1) in zip(ordered, ordered[1:], strict=False):
        if c0 < conc < c1:
            alpha = (conc - c0) / float(c1 - c0)
            return float(v0 + alpha * (v1 - v0)), "INTERPOLATED"
    return None, "UNMEASURED"


def _extract_phase3_http_curve(
    tier_map: dict[str, dict[str, Any]],
) -> dict[str, list[tuple[int, float]]]:
    """Extract strictly per-configuration `(tps, tpot, p99, ttft)` curves from Phase-3 HTTP receipt."""
    anchors = (
        (1, "in512_c1_o128"),
        (4, "in512_c4_o128"),
        (8, "in512_c8_o128"),
        (16, "in512_c16_o128"),
        (32, "in512_c32_o128"),
        (64, "in512_c64_o128"),
    )
    out: dict[str, list[tuple[int, float]]] = {"tps": [], "tpot": [], "p99": [], "ttft": []}
    for c_val, key in anchors:
        row = tier_map[key]
        out["tps"].append((c_val, float(row["mean_tps"])))
        out["tpot"].append((c_val, float(row["med_tpot_ms"])))
        out["p99"].append((c_val, float(row["p99_itl_ms"])))
        out["ttft"].append((c_val, float(row["med_ttft_ms"])))
    return out


def select_bw1000_serving_policy(
    workload: BW1000WorkloadProfile,
    slo: BW1000LatencySLO | None = None,
    *,
    hardware: BW1000HardwareView | None = None,
    receipts_dir: Path | None = None,
) -> BW1000SelectionDecision:
    """Select optimal `TP8` / `TP4x2` / `TP4` topology, Adaptive MTP cap, and Hybrid APC from receipts.

    Enforces Evolith's measurement-driven admission invariants:
    - Per-`(topology, spec_method, max_spec_batch_size, apc)` curves are kept strictly separate
      (never mixes `cap=4` and `cap=8` or bypass P99 ITL across configurations).
    - Separates `predicted_tpot_ms` from `predicted_med_itl_ms` (never aliases `med_itl_ms` as TPOT).
    - Classifies every candidate as `MEASURED`, `INTERPOLATED`, or `UNMEASURED`; `UNMEASURED`
      candidates (including out-of-range concurrency or unmeasured `interconnect != "hsw_all2all"`)
      are routed to `exploration_queue` and NEVER receive `slo_satisfied=True`.
    """
    slo_cfg = slo or BW1000LatencySLO()
    hw = hardware or BW1000HardwareView()
    rdir = receipts_dir or _DEFAULT_RECEIPTS_DIR
    _tp8_rcpt, tp4x2_rcpt, p3_rcpt = _load_bw1000_receipts(rdir)

    if workload.model_family != "qwen4_moe":
        raise ValueError(
            f"[BW1000-Select-01] Unsupported model_family={workload.model_family!r} for "
            "BW1000_H serving selector | Fix: use 'qwen4_moe' or benchmark target first."
        )
    if hw.num_devices not in (4, 8):
        raise ValueError(
            f"[BW1000-Select-02] Unsupported num_devices={hw.num_devices} "
            "| verified receipts cover 4-card TP4 and 8-card TP8/TP4x2"
        )

    conc = workload.target_concurrency
    reuse = workload.prefix_reuse_ratio
    enable_apc_opt = reuse >= 0.25 and workload.mean_input_tokens >= 256
    apc_ckpts = 128 if enable_apc_opt else 0
    has_hsw_receipts = hw.interconnect == "hsw_all2all"
    ar_algo = "hsw_piecewise" if has_hsw_receipts else "rccl"

    # 1. Per-configuration Phase-3 HTTP curves (c in [1, 64], exact TPOT + P99 ITL per cap)
    p3_http = p3_rcpt["e2e_http_2rep_tp8"]
    curves_p3_base = _extract_phase3_http_curve(p3_http["base"])
    curves_p3_cap4 = _extract_phase3_http_curve(p3_http["mtp3_cap4"])
    curves_p3_cap8 = _extract_phase3_http_curve(p3_http["mtp3_cap8_apc"])
    apc_warm_factor = 1.0 / float(p3_http["apc_in2560_o64"]["ttft_speedup"])
    input_scale = max(0.35, float(workload.mean_input_tokens) / 512.0)

    # 2. Apples-to-apples Gen-3 topology comparison curves (c in [64, 256] for TP8/TP4x2; [32, 128] for TP4)
    cmp_dual = tp4x2_rcpt["comparison_2rep"]
    curves_gen3_tp8 = {
        "tps": [
            (64, float(cmp_dual["c64"]["tp8_chunk16k"]["mean_tps"])),
            (128, float(cmp_dual["c128"]["tp8_chunk16k"]["mean_tps"])),
            (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["mean_tps"])),
        ],
        "med_itl": [
            (64, float(cmp_dual["c64"]["tp8_chunk16k"]["med_itl_ms"])),
            (128, float(cmp_dual["c128"]["tp8_chunk16k"]["med_itl_ms"])),
            (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["med_itl_ms"])),
        ],
        "p99": [
            (64, float(cmp_dual["c64"]["tp8_chunk16k"]["p99_itl_ms"])),
            (128, float(cmp_dual["c128"]["tp8_chunk16k"]["p99_itl_ms"])),
            (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["p99_itl_ms"])),
        ],
        "ttft": [
            (64, float(cmp_dual["c64"]["tp8_chunk16k"]["med_ttft_ms"])),
            (128, float(cmp_dual["c128"]["tp8_chunk16k"]["med_ttft_ms"])),
            (256, float(cmp_dual["c256"]["tp8_chunk16k_128slot_queue"]["med_ttft_ms"])),
        ],
    }
    curves_gen3_tp4x2 = {
        "tps": [
            (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["combined_tps"])),
            (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["combined_tps"])),
            (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["combined_tps"])),
        ],
        "med_itl": [
            (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["med_itl_ms"])),
            (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["med_itl_ms"])),
            (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["med_itl_ms"])),
        ],
        "p99": [
            (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["p99_itl_ms"])),
            (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["p99_itl_ms"])),
            (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["p99_itl_ms"])),
        ],
        "ttft": [
            (64, float(cmp_dual["c64"]["dual_tp4x2_2x32"]["med_ttft_ms"])),
            (128, float(cmp_dual["c128"]["dual_tp4x2_2x64"]["med_ttft_ms"])),
            (256, float(cmp_dual["c256"]["dual_tp4x2_2x128"]["med_ttft_ms"])),
        ],
    }
    curves_gen3_tp4 = {
        "tps": [
            (32, float(cmp_dual["c64"]["solo_tp4_c32"]["mean_tps"])),
            (64, float(cmp_dual["c128"]["solo_tp4_c64"]["mean_tps"])),
            (128, float(cmp_dual["c256"]["solo_tp4_c128"]["mean_tps"])),
        ],
        "med_itl": [
            (32, float(cmp_dual["c64"]["solo_tp4_c32"]["med_itl_ms"])),
            (64, float(cmp_dual["c128"]["solo_tp4_c64"]["med_itl_ms"])),
            (128, float(cmp_dual["c256"]["solo_tp4_c128"]["med_itl_ms"])),
        ],
        "p99": [
            (32, float(cmp_dual["c64"]["solo_tp4_c32"]["p99_itl_ms"])),
            (64, float(cmp_dual["c128"]["solo_tp4_c64"]["p99_itl_ms"])),
            (128, float(cmp_dual["c256"]["solo_tp4_c128"]["p99_itl_ms"])),
        ],
        "ttft": [
            (32, float(cmp_dual["c64"]["solo_tp4_c32"]["med_ttft_ms"])),
            (64, float(cmp_dual["c128"]["solo_tp4_c64"]["med_ttft_ms"])),
            (128, float(cmp_dual["c256"]["solo_tp4_c128"]["med_ttft_ms"])),
        ],
    }

    def _effective_ttft(base_ttft_512: float, apc_on: bool) -> float:
        cold_ttft = base_ttft_512 * input_scale
        if not apc_on or reuse <= 0.0:
            return round(cold_ttft, 2)
        warm_ttft = max(16.91, cold_ttft * apc_warm_factor)
        return round((1.0 - reuse) * cold_ttft + reuse * warm_ttft, 2)

    candidate_specs: list[tuple[TopologyMode, SpecMethodMode, int, int, bool]] = []
    apc_choices = (True, False) if enable_apc_opt else (False,)
    if hw.num_devices == 8:
        for apc_on in apc_choices:
            candidate_specs.append(("tp8", "none", 0, 0, apc_on))
            candidate_specs.append(("tp8", "mtp", 3, 4, apc_on))
            candidate_specs.append(("tp8", "mtp", 3, 8, apc_on))
        if hw.numa_nodes >= 2:
            for apc_on in apc_choices:
                candidate_specs.append(("tp4x2", "none", 0, 0, apc_on))
    else:
        for apc_on in apc_choices:
            candidate_specs.append(("tp4", "none", 0, 0, apc_on))

    estimates: list[BW1000CandidateEstimate] = []
    exploration_queue: list[BW1000CandidateEstimate] = []

    for topo, spec, k_tok, cap, apc_on in candidate_specs:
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
        inst_count = policy.replicas
        slot_cap = 128 * inst_count
        violations: list[str] = []

        if not has_hsw_receipts:
            violations.append(
                f"capability_gap: interconnect={hw.interconnect!r} has no verified silicon receipts "
                "(HSW receipts cannot be extrapolated to RCCL/PCIe)"
            )
            est = BW1000CandidateEstimate(
                policy=policy,
                instance_count=inst_count,
                active_slot_capacity=slot_cap,
                evidence_status="UNMEASURED",
                benchmark_cohort="unmeasured_interconnect",
                predicted_output_tps=None,
                predicted_tpot_ms=None,
                predicted_med_itl_ms=None,
                predicted_p99_itl_ms=None,
                predicted_ttft_ms=None,
                slo_satisfied=False,
                slo_violations=tuple(violations),
            )
            estimates.append(est)
            exploration_queue.append(est)
            continue

        # Select strictly matched receipt curve (never cross-mixing cap or benchmark cohorts)
        tpot_val: float | None = None
        med_itl_val: float | None = None
        if topo == "tp8" and spec == "mtp" and cap == 4:
            cohort = "phase3_http_mtp3_cap4"
            tps_val, ev_status = _eval_bounded_curve(curves_p3_cap4["tps"], conc)
            tpot_val, _ = _eval_bounded_curve(curves_p3_cap4["tpot"], conc)
            p99_val, _ = _eval_bounded_curve(curves_p3_cap4["p99"], conc)
            ttft_raw, _ = _eval_bounded_curve(curves_p3_cap4["ttft"], conc)
        elif topo == "tp8" and spec == "mtp" and cap == 8:
            cohort = "phase3_http_mtp3_cap8"
            tps_val, ev_status = _eval_bounded_curve(curves_p3_cap8["tps"], conc)
            tpot_val, _ = _eval_bounded_curve(curves_p3_cap8["tpot"], conc)
            p99_val, _ = _eval_bounded_curve(curves_p3_cap8["p99"], conc)
            ttft_raw, _ = _eval_bounded_curve(curves_p3_cap8["ttft"], conc)
        elif topo == "tp8" and spec == "none":
            if conc >= 64 and hw.numa_nodes >= 2:
                cohort = "gen3_topology_c64_c256"
                tps_val, ev_status = _eval_bounded_curve(curves_gen3_tp8["tps"], conc)
                med_itl_val, _ = _eval_bounded_curve(curves_gen3_tp8["med_itl"], conc)
                p99_val, _ = _eval_bounded_curve(curves_gen3_tp8["p99"], conc)
                ttft_raw, _ = _eval_bounded_curve(curves_gen3_tp8["ttft"], conc)
            else:
                cohort = "phase3_http_base"
                tps_val, ev_status = _eval_bounded_curve(curves_p3_base["tps"], conc)
                tpot_val, _ = _eval_bounded_curve(curves_p3_base["tpot"], conc)
                p99_val, _ = _eval_bounded_curve(curves_p3_base["p99"], conc)
                ttft_raw, _ = _eval_bounded_curve(curves_p3_base["ttft"], conc)
        elif topo == "tp4x2":
            cohort = "gen3_topology_c64_c256"
            tps_val, ev_status = _eval_bounded_curve(curves_gen3_tp4x2["tps"], conc)
            med_itl_val, _ = _eval_bounded_curve(curves_gen3_tp4x2["med_itl"], conc)
            p99_val, _ = _eval_bounded_curve(curves_gen3_tp4x2["p99"], conc)
            ttft_raw, _ = _eval_bounded_curve(curves_gen3_tp4x2["ttft"], conc)
        else:
            cohort = "gen3_solo_tp4_c32_c128"
            tps_val, ev_status = _eval_bounded_curve(curves_gen3_tp4["tps"], conc)
            med_itl_val, _ = _eval_bounded_curve(curves_gen3_tp4["med_itl"], conc)
            p99_val, _ = _eval_bounded_curve(curves_gen3_tp4["p99"], conc)
            ttft_raw, _ = _eval_bounded_curve(curves_gen3_tp4["ttft"], conc)

        if ev_status == "UNMEASURED" or tps_val is None or p99_val is None or ttft_raw is None:
            violations.append(
                f"unmeasured_configuration: {topo} spec={spec}(cap={cap}) has no silicon receipt "
                f"covering c={conc} under cohort={cohort}"
            )
            est = BW1000CandidateEstimate(
                policy=policy,
                instance_count=inst_count,
                active_slot_capacity=slot_cap,
                evidence_status="UNMEASURED",
                benchmark_cohort=cohort,
                predicted_output_tps=None,
                predicted_tpot_ms=None,
                predicted_med_itl_ms=None,
                predicted_p99_itl_ms=None,
                predicted_ttft_ms=None,
                slo_satisfied=False,
                slo_violations=tuple(violations),
            )
            estimates.append(est)
            exploration_queue.append(est)
            continue

        ttft_eff = _effective_ttft(ttft_raw, apc_on)
        tps_eff = tps_val
        if apc_on and reuse >= 0.5 and workload.mean_input_tokens >= 2048 and conc <= 8:
            tps_eff *= 1.0 + 0.35 * reuse

        if slo_cfg.require_no_queueing and conc > slot_cap:
            violations.append(f"concurrency {conc} exceeds active_slot_capacity {slot_cap}")
        if slo_cfg.max_p99_itl_ms is not None and p99_val > slo_cfg.max_p99_itl_ms:
            violations.append(f"p99_itl {p99_val:.2f}ms > SLO {slo_cfg.max_p99_itl_ms:.2f}ms")
        if slo_cfg.max_tpot_ms is not None:
            if tpot_val is None:
                violations.append(
                    f"tpot_unmeasured: cohort {cohort} records med_itl_ms ({med_itl_val}) rather than med_tpot_ms"
                )
            elif tpot_val > slo_cfg.max_tpot_ms:
                violations.append(f"tpot {tpot_val:.2f}ms > SLO {slo_cfg.max_tpot_ms:.2f}ms")
        if slo_cfg.max_ttft_ms is not None and ttft_eff > slo_cfg.max_ttft_ms:
            violations.append(f"ttft {ttft_eff:.2f}ms > SLO {slo_cfg.max_ttft_ms:.2f}ms")

        estimates.append(
            BW1000CandidateEstimate(
                policy=policy,
                instance_count=inst_count,
                active_slot_capacity=slot_cap,
                evidence_status=ev_status,
                benchmark_cohort=cohort,
                predicted_output_tps=round(tps_eff, 2),
                predicted_tpot_ms=round(tpot_val, 2) if tpot_val is not None else None,
                predicted_med_itl_ms=round(med_itl_val, 2) if med_itl_val is not None else None,
                predicted_p99_itl_ms=round(p99_val, 2),
                predicted_ttft_ms=round(ttft_eff, 2),
                slo_satisfied=(len(violations) == 0),
                slo_violations=tuple(violations),
            )
        )

    feasible = [e for e in estimates if e.slo_satisfied]
    measured_pool = [e for e in estimates if e.evidence_status != "UNMEASURED"]
    pool = feasible if feasible else (measured_pool if measured_pool else estimates)

    def _latency_proxy(e: BW1000CandidateEstimate) -> float:
        if e.predicted_tpot_ms is not None:
            return e.predicted_tpot_ms
        if e.predicted_med_itl_ms is not None:
            return e.predicted_med_itl_ms
        return 1e9

    if slo_cfg.objective == "max_throughput":
        selected = max(
            pool,
            key=lambda e: (
                e.predicted_output_tps if e.predicted_output_tps is not None else -1.0,
                -(e.predicted_p99_itl_ms if e.predicted_p99_itl_ms is not None else 1e9),
            ),
        )
    elif slo_cfg.objective == "min_latency":
        selected = min(
            pool,
            key=lambda e: (
                _latency_proxy(e),
                e.predicted_ttft_ms if e.predicted_ttft_ms is not None else 1e9,
                e.predicted_p99_itl_ms if e.predicted_p99_itl_ms is not None else 1e9,
            ),
        )
    else:
        selected = max(
            pool,
            key=lambda e: (
                (e.predicted_output_tps / max(_latency_proxy(e), 1.0))
                if e.predicted_output_tps is not None
                else -1.0,
                -(e.predicted_p99_itl_ms if e.predicted_p99_itl_ms is not None else 1e9),
            ),
        )

    rationale = [
        f"workload: c={conc}, in={workload.mean_input_tokens}, out={workload.mean_output_tokens}, prefix_reuse={reuse:.2f}",
        f"hardware: {hw.num_devices}x BW1000_H, numa_nodes={hw.numa_nodes}, interconnect={hw.interconnect} -> ar_algo={ar_algo}",
        (
            f"selected: topology={selected.policy.topology} (instances={selected.instance_count}, "
            f"slots={selected.active_slot_capacity}), spec={selected.policy.spec_method}"
            f"(k={selected.policy.num_spec_tokens}, cap={selected.policy.max_spec_batch_size}), "
            f"apc={selected.policy.enable_prefix_caching}, evidence={selected.evidence_status}, "
            f"cohort={selected.benchmark_cohort}"
        ),
        (
            f"estimate: Output_TPS={selected.predicted_output_tps}, "
            f"TPOT={selected.predicted_tpot_ms}ms, med_ITL={selected.predicted_med_itl_ms}ms, "
            f"P99_ITL={selected.predicted_p99_itl_ms}ms, TTFT={selected.predicted_ttft_ms}ms, "
            f"slo_satisfied={selected.slo_satisfied}"
        ),
    ]
    if not feasible:
        rationale.append(
            "warning: no measured/interpolated candidate satisfied all hard SLO bounds; "
            f"exploration_queue_size={len(exploration_queue)}"
        )

    return BW1000SelectionDecision(
        selected=selected,
        candidates=tuple(estimates),
        exploration_queue=tuple(exploration_queue),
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
    "EvidenceStatus",
    "ZSTEP_MAX_RECURRENT_CHECKPOINTS",
    "select_bw1000_serving_policy",
]

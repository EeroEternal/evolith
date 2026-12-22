"""Hygon DCU BW1000 (`gfx936` / DTK 26.10 / HSW) xengine target registrations & SLO policy selector."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target

TopologyMode = Literal["tp8", "tp4x2", "tp4"]
SpecMethodMode = Literal["none", "mtp"]
SelectionObjective = Literal["max_throughput", "min_latency", "balanced"]
EvidenceStatus = Literal["MEASURED", "INTERPOLATED", "ESTIMATED", "UNMEASURED"]

# xengine SHM `replay_mask` is `u8` with `0xFF` reserved as the no-save sentinel (slots 0..254 -> max 255).
XENGINE_MAX_RECURRENT_CHECKPOINTS: int = 255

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
        if not (0 <= self.num_recurrent_checkpoints <= XENGINE_MAX_RECURRENT_CHECKPOINTS):
            raise ValueError(
                f"[BW1000-Policy-06] num_recurrent_checkpoints={self.num_recurrent_checkpoints} "
                f"outside 0..{XENGINE_MAX_RECURRENT_CHECKPOINTS} "
                "| xengine SHM u8 replay_mask reserves 0xFF as no-save sentinel "
                f"| Fix: choose a checkpoint count in 0..={XENGINE_MAX_RECURRENT_CHECKPOINTS}."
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
            "XENGINE_BACKEND": "dcu",
            "XENGINE_DCU_GFX_ARCH": self.gfx_arch,
            "XENGINE_DCU_AR_ALGO": self.ar_algo,
            "XENGINE_DCU_AR_BLOCKS": str(self.ar_blocks),
            "XENGINE_DCU_AR_THREADS": str(self.ar_threads),
            "XENGINE_DCU_AR_ONESHOT_MAX_BYTES": str(self.ar_oneshot_max_bytes),
            "XENGINE_DCU_AR_TWOSHOT_MAX_BYTES": str(self.ar_twoshot_max_bytes),
            "XENGINE_DCU_AR_FUSE_RMSNORM_MIN_ROWS": str(self.ar_fuse_rmsnorm_min_rows),
            "XENGINE_DCU_GEMM_BACKEND": self.gemm_backend,
            "XENGINE_DCU_SKINNY_GEMV_MAX_M": str(self.skinny_gemv_max_m),
            "XENGINE_DCU_FP8_DEQUANT_MODE": self.fp8_dequant_mode,
            "XENGINE_DCU_MOE_BACKEND": self.moe_backend,
            "XENGINE_DCU_ATTN_BACKEND": self.attn_backend,
            "XENGINE_DCU_ENABLE_HIP_GRAPH": "1" if self.enable_hip_graph else "0",
            "XENGINE_DCU_ENABLE_TILELANG": "1" if self.enable_tilelang else "0",
            "XENGINE_DCU_ENABLE_DUSHMEM": "1" if self.enable_dushmem else "0",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
            "XENGINE_SPEC_METHOD": self.spec_method,
            "XENGINE_NUM_SPEC_TOKENS": str(self.num_spec_tokens),
            "XENGINE_MAX_SPEC_BATCH_SIZE": str(self.max_spec_batch_size),
            "XENGINE_MAX_PREFILL_CHUNK": str(self.max_prefill_chunk),
        }

    def to_serve_args(self) -> list[str]:
        """Return canonical `xe-server serve` CLI arguments for this policy."""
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


def _load_bw1000_receipts(
    receipts_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    tp8_path = receipts_dir / "bw1000_gen3_tp8_chunk16k.json"
    tp4x2_path = receipts_dir / "bw1000_gen3_tp4x2_vs_solo_tp4.json"
    p3_path = receipts_dir / "bw1000_phase3_timeline_apc_mtp.json"
    p5_path = receipts_dir / "bw1000_phase5_swizzle_db_splitv_receipt.json"
    for p in (tp8_path, tp4x2_path, p3_path, p5_path):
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
        json.loads(p5_path.read_text(encoding="utf-8")),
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


def _parse_scenario_key(key: str) -> tuple[int, int, int] | None:
    """Parse canonical receipt keys like `in512_c64_o128` into `(in_tok, conc, out_tok)`."""
    parts = key.split("_")
    if len(parts) != 3:
        return None
    if not (parts[0].startswith("in") and parts[1].startswith("c") and parts[2].startswith("o")):
        return None
    try:
        return int(parts[0][2:]), int(parts[1][1:]), int(parts[2][1:])
    except ValueError:
        return None


def _build_receipt_index(
    p5_rcpt: dict[str, Any],
    p3_rcpt: dict[str, Any],
    tp4x2_rcpt: dict[str, Any],
) -> tuple[
    dict[tuple[str, str, int, bool, int, int], tuple[str, dict[str, list[tuple[int, float]]]]],
    int,
    dict[str, float],
    dict[str, float],
]:
    """Index silicon receipts strictly by `(topology, spec_method, cap, apc_enabled, in_tok, out_tok)`.

    Guarantees zero cross-workload, cross-cap, cross-APC, or nominal-vs-actual `avg_in` contamination.
    """
    index: dict[
        tuple[str, str, int, bool, int, int], tuple[str, dict[str, list[tuple[int, float]]]]
    ] = {}

    def _add_point(
        key: tuple[str, str, int, bool, int, int],
        cohort: str,
        conc: int,
        row: dict[str, Any],
    ) -> None:
        if key not in index:
            index[key] = (cohort, {"tps": [], "tpot": [], "med_itl": [], "p99": [], "ttft": []})
        curves = index[key][1]
        curves["tps"].append((conc, float(row["mean_tps"])))
        if "med_tpot_ms" in row:
            curves["tpot"].append((conc, float(row["med_tpot_ms"])))
        if "med_itl_ms" in row:
            curves["med_itl"].append((conc, float(row["med_itl_ms"])))
        curves["p99"].append((conc, float(row["p99_itl_ms"])))
        curves["ttft"].append((conc, float(row["med_ttft_ms"])))

    p5_http = p5_rcpt["e2e_http_2rep"]
    p5_tiers: tuple[tuple[str, TopologyMode, SpecMethodMode, int, bool, str], ...] = (
        ("tp8_base", "tp8", "none", 0, False, "phase5_http_tp8_base"),
        ("tp8_mtp3_cap4", "tp8", "mtp", 4, False, "phase5_http_mtp3_cap4"),
        ("tp8_mtp3_cap8_apc", "tp8", "mtp", 8, True, "phase5_http_mtp3_cap8_apc"),
        ("tp4x2_numa_pinned", "tp4x2", "none", 0, False, "phase5_http_tp4x2"),
    )
    for tier_name, topo, spec, cap, apc_on, cohort_prefix in p5_tiers:
        for sc_key, row in p5_http.get(tier_name, {}).items():
            parsed = _parse_scenario_key(sc_key)
            if parsed is None:
                continue
            in_tok, conc, out_tok = parsed
            if "avg_in" not in row:
                raise ValueError(
                    f"[BW1000-Receipt-03] Missing exact avg_in on {tier_name}.{sc_key} "
                    "| Phase-5 receipts require tokenizer-verified prompt lengths "
                    "| Fix: record avg_in matching the scenario input token count."
                )
            measured_in = float(row["avg_in"])
            if not math.isfinite(measured_in) or measured_in != float(in_tok):
                raise ValueError(
                    f"[BW1000-Receipt-03] Prompt-length mismatch on {tier_name}.{sc_key}: "
                    f"avg_in={row['avg_in']!r} != exact in_tok={in_tok} "
                    "| prevents binding rounded or mismatched prompt lengths as MEASURED "
                    "| Fix: re-measure with exact tokenizer-calibrated prompts."
                )
            for bound_key, expected_val in (
                ("min_input_tokens", in_tok),
                ("max_input_tokens", in_tok),
                ("min_output_tokens", out_tok),
                ("max_output_tokens", out_tok),
            ):
                if bound_key in row:
                    bound_val = float(row[bound_key])
                    if not math.isfinite(bound_val) or bound_val != float(expected_val):
                        raise ValueError(
                            f"[BW1000-Receipt-03] Per-request token bound mismatch on "
                            f"{tier_name}.{sc_key}: {bound_key}={row[bound_key]!r} != {expected_val} "
                            "| average length alone cannot hide per-request token variance "
                            "| Fix: ensure every request matches target token count."
                        )
            if "completed_requests" in row:
                comp_reqs = int(row["completed_requests"])
                if comp_reqs < conc:
                    raise ValueError(
                        f"[BW1000-Receipt-03] Incomplete request cohort on {tier_name}.{sc_key}: "
                        f"completed_requests={comp_reqs} < conc={conc}"
                    )
            _add_point(
                (topo, spec, cap, apc_on, in_tok, out_tok),
                f"{cohort_prefix}_in{in_tok}_o{out_tok}",
                conc,
                row,
            )

    # Solo 4-card TP4 receipt anchors (`in=512, out=128, c=32/64/128, apc=False`)
    cmp_dual = tp4x2_rcpt["comparison_2rep"]
    for conc, parent_key, sub_key in (
        (32, "c64", "solo_tp4_c32"),
        (64, "c128", "solo_tp4_c64"),
        (128, "c256", "solo_tp4_c128"),
    ):
        _add_point(
            ("tp4", "none", 0, False, 512, 128),
            "gen3_solo_tp4_in512_o128",
            conc,
            cmp_dual[parent_key][sub_key],
        )

    # Phase-3 exact Hybrid APC warm vs cold receipt: bind strictly to measured `avg_in` (2409),
    # never to the nominal scenario key label (`in2560`), so unmeasured 2560 APC stays UNMEASURED.
    apc_2560 = p3_rcpt["e2e_http_2rep_tp8"]["apc_in2560_o64"]
    cold_c1 = apc_2560["cold_c1"]
    warm_a = apc_2560["warm_c1_a"]
    warm_b = apc_2560["warm_c1_b"]
    cold_avg = float(cold_c1["avg_in"])
    warm_a_avg = float(warm_a["avg_in"])
    warm_b_avg = float(warm_b["avg_in"])
    if (
        not (math.isfinite(cold_avg) and cold_avg.is_integer())
        or warm_a_avg != cold_avg
        or warm_b_avg != cold_avg
    ):
        raise ValueError(
            "[BW1000-Receipt-02] Inconsistent or non-integer avg_in across apc_in2560_o64 cold/warm entries"
        )
    apc_measured_in = int(cold_avg)
    cold_row = {
        "mean_tps": float(cold_c1["output_tps"]),
        "med_tpot_ms": float(cold_c1["med_tpot_ms"]),
        "p99_itl_ms": float(cold_c1["p99_itl_ms"]),
        "med_ttft_ms": float(cold_c1["med_ttft_ms"]),
    }
    warm_row = {
        "mean_tps": round(0.5 * (float(warm_a["output_tps"]) + float(warm_b["output_tps"])), 2),
        "med_tpot_ms": round(0.5 * (float(warm_a["med_tpot_ms"]) + float(warm_b["med_tpot_ms"])), 2),
        "p99_itl_ms": max(float(warm_a["p99_itl_ms"]), float(warm_b["p99_itl_ms"])),
        "med_ttft_ms": round(0.5 * (float(warm_a["med_ttft_ms"]) + float(warm_b["med_ttft_ms"])), 2),
    }
    _add_point(
        ("tp8", "mtp", 8, True, apc_measured_in, 64),
        f"phase3_http_apc_in{apc_measured_in}_o64_cold",
        1,
        cold_row,
    )
    return index, apc_measured_in, cold_row, warm_row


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
    _tp8_rcpt, tp4x2_rcpt, p3_rcpt, p5_rcpt = _load_bw1000_receipts(rdir)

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
    in_tok = workload.mean_input_tokens
    out_tok = workload.mean_output_tokens
    apc_ckpts = 128
    has_hsw_receipts = hw.interconnect == "hsw_all2all"
    ar_algo = "hsw_piecewise" if has_hsw_receipts else "rccl"

    receipt_index, apc_measured_in, apc_cold, apc_warm = _build_receipt_index(
        p5_rcpt, p3_rcpt, tp4x2_rcpt
    )

    candidate_specs: list[tuple[TopologyMode, SpecMethodMode, int, int, bool]] = []
    if hw.num_devices == 8:
        # Always evaluate exact APC-off and APC-on variants explicitly so APC receipts never cross-alias.
        candidate_specs.extend(
            [
                ("tp8", "none", 0, 0, False),
                ("tp8", "mtp", 3, 4, False),
                ("tp8", "mtp", 3, 8, False),
                ("tp8", "mtp", 3, 8, True),
            ]
        )
        if reuse > 0.0:
            candidate_specs.extend(
                [
                    ("tp8", "none", 0, 0, True),
                    ("tp8", "mtp", 3, 4, True),
                ]
            )
        if hw.numa_nodes >= 2:
            candidate_specs.append(("tp4x2", "none", 0, 0, False))
            if reuse > 0.0:
                candidate_specs.append(("tp4x2", "none", 0, 0, True))
    else:
        candidate_specs.append(("tp4", "none", 0, 0, False))
        if reuse > 0.0:
            candidate_specs.append(("tp4", "none", 0, 0, True))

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

        # Look up strictly matched `(topology, spec, cap, apc_on, in_tok, out_tok)` receipt slice.
        idx_key = (topo, spec, cap, apc_on, in_tok, out_tok)
        tps_val: float | None = None
        tpot_val: float | None = None
        med_itl_val: float | None = None
        p99_val: float | None = None
        ttft_val: float | None = None
        ev_status: EvidenceStatus = "UNMEASURED"
        cohort = f"unmeasured_{topo}_{spec}_cap{cap}_apc{int(apc_on)}_in{in_tok}_o{out_tok}"

        if reuse > 0.0:
            # Only `(tp8, mtp, cap=8, apc=True, in=apc_measured_in, out=64, c=1)` has warm+cold APC receipts.
            if idx_key == ("tp8", "mtp", 8, True, apc_measured_in, 64) and conc == 1:
                if reuse == 1.0:
                    cohort = f"phase3_http_apc_in{apc_measured_in}_o64_warm"
                    ev_status = "MEASURED"
                    tps_val = apc_warm["mean_tps"]
                    tpot_val = apc_warm["med_tpot_ms"]
                    p99_val = apc_warm["p99_itl_ms"]
                    ttft_val = apc_warm["med_ttft_ms"]
                else:
                    cohort = f"phase3_http_apc_in{apc_measured_in}_o64_blended_estimate"
                    ev_status = "ESTIMATED"
                    tps_val = (1.0 - reuse) * apc_cold["mean_tps"] + reuse * apc_warm["mean_tps"]
                    tpot_val = (1.0 - reuse) * apc_cold["med_tpot_ms"] + reuse * apc_warm["med_tpot_ms"]
                    p99_val = max(apc_cold["p99_itl_ms"], apc_warm["p99_itl_ms"])
                    ttft_val = (1.0 - reuse) * apc_cold["med_ttft_ms"] + reuse * apc_warm["med_ttft_ms"]
            elif not apc_on and idx_key in receipt_index:
                # APC disabled cannot benefit from prefix reuse, so its cold receipt remains exact.
                cohort, curves = receipt_index[idx_key]
                tps_val, ev_status = _eval_bounded_curve(curves["tps"], conc)
                tpot_val, _ = _eval_bounded_curve(curves["tpot"], conc)
                med_itl_val, _ = _eval_bounded_curve(curves["med_itl"], conc)
                p99_val, _ = _eval_bounded_curve(curves["p99"], conc)
                ttft_val, _ = _eval_bounded_curve(curves["ttft"], conc)
        elif idx_key in receipt_index:
            cohort, curves = receipt_index[idx_key]
            tps_val, ev_status = _eval_bounded_curve(curves["tps"], conc)
            tpot_val, _ = _eval_bounded_curve(curves["tpot"], conc)
            med_itl_val, _ = _eval_bounded_curve(curves["med_itl"], conc)
            p99_val, _ = _eval_bounded_curve(curves["p99"], conc)
            ttft_val, _ = _eval_bounded_curve(curves["ttft"], conc)

        if ev_status == "UNMEASURED" or tps_val is None or p99_val is None or ttft_val is None:
            violations.append(
                f"unmeasured_configuration: {topo} spec={spec}(cap={cap}) apc={apc_on} has no "
                f"silicon receipt covering in={in_tok}, out={out_tok}, c={conc}, reuse={reuse:.2f}"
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

        if ev_status == "ESTIMATED":
            violations.append(
                f"estimated_only: blended prefix_reuse={reuse:.2f} is estimated from cold/warm "
                "receipts and requires direct silicon measurement for strict SLO admission"
            )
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
        if slo_cfg.max_ttft_ms is not None and ttft_val > slo_cfg.max_ttft_ms:
            violations.append(f"ttft {ttft_val:.2f}ms > SLO {slo_cfg.max_ttft_ms:.2f}ms")

        est = BW1000CandidateEstimate(
            policy=policy,
            instance_count=inst_count,
            active_slot_capacity=slot_cap,
            evidence_status=ev_status,
            benchmark_cohort=cohort,
            predicted_output_tps=round(tps_val, 2),
            predicted_tpot_ms=round(tpot_val, 2) if tpot_val is not None else None,
            predicted_med_itl_ms=round(med_itl_val, 2) if med_itl_val is not None else None,
            predicted_p99_itl_ms=round(p99_val, 2),
            predicted_ttft_ms=round(ttft_val, 2),
            slo_satisfied=(len(violations) == 0),
            slo_violations=tuple(violations),
        )
        estimates.append(est)
        if ev_status == "ESTIMATED":
            exploration_queue.append(est)

    feasible = [e for e in estimates if e.slo_satisfied]
    measured_pool = [e for e in estimates if e.evidence_status in ("MEASURED", "INTERPOLATED")]
    estimated_pool = [e for e in estimates if e.evidence_status == "ESTIMATED"]
    pool = (
        feasible
        if feasible
        else (measured_pool if measured_pool else (estimated_pool if estimated_pool else estimates))
    )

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
            "knowledge_packs/hygon_bw1000/evidence/bw1000_phase5_swizzle_db_splitv_receipt.json",
            "knowledge_packs/hygon_bw1000/evidence/bw1000_phase3_timeline_apc_mtp.json",
            "knowledge_packs/hygon_bw1000/evidence/bw1000_gen3_tp4x2_vs_solo_tp4.json",
        ),
    )


DCU_BW1000_QWEN35_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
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
        entrypoint="evolith.targets.xengine.dcu:DcuBW1000Policy",
        supported_precision_tracks=("lossless",),
        policy_schema="DcuBW1000Policy",
    )
)

DCU_BW1000_QWEN4_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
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
        entrypoint="evolith.targets.xengine.dcu:DcuBW1000Policy",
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
    "XENGINE_MAX_RECURRENT_CHECKPOINTS",
    "select_bw1000_serving_policy",
]

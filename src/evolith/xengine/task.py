from __future__ import annotations

import os
import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, StrictInt, model_validator

from evolith.core.patch_safety import (
    BANNED_SIMULATION_ENV_KEYS,
    scan_banned_runtime_env,
)
from evolith.core.patch_safety import PatchStats as PatchStats
from evolith.core.patch_safety import RedTeamFinding as RedTeamFinding
from evolith.core.patch_safety import RedTeamReport as RedTeamReport
from evolith.core.topology import LossyQualityGateSpec, PrecisionTrack
from evolith.xengine.forced_replay import ForcedReplayGateSpec
from evolith.xengine.replay_contract import ReplayContract

_ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_FORBIDDEN_ENV_KEYS = frozenset(
    {
        "PATH",
        "PYTHONPATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "HOME",
        "HOST_UID",
        "HOST_GID",
    }
) | BANNED_SIMULATION_ENV_KEYS


def verification_round_order(repeat: int) -> tuple[str, str]:
    """Alternate candidate and baseline first to balance order bias."""
    return ("candidate", "baseline") if repeat % 2 == 0 else ("baseline", "candidate")


def matches_verification_round(receipt: dict, repeat: int) -> bool:
    recorded = receipt.get("repeat")
    return (
        type(recorded) is int
        and recorded == repeat
        and receipt.get("round_order") == list(verification_round_order(repeat))
    )


class CandidateStatus(str, Enum):
    PROPOSED = "proposed"
    LOCAL_REJECTED = "local_rejected"
    FORMAL_INCONCLUSIVE = "formal_inconclusive"
    SCREEN_REJECTED = "screen_rejected"
    VERIFY_REJECTED = "verify_rejected"
    ACCEPTED = "accepted"
    FAILED = "failed"


class TierMetric(BaseModel):
    label: str
    repeat: int
    output_throughput_tok_s: float
    median_ttft_ms: float
    mean_tpot_ms: float
    p99_itl_ms: float
    steps: int | None = None
    overlapped_decode_steps: int | None = None
    mean_acceptance_length: float | None = None
    prefix_cache_hit_rate: float | None = None
    idle_kv_cache_usage: float | None = None
    non_spec_throughput_tok_s: float | None = None
    peak_vram_used_mib: float | None = None


class ProposalMetadata(BaseModel):
    hypothesis: str = "Focused runtime/kernel throughput optimization"
    niche_key: str = "(plane=auto,target=deepseek_v41)"
    patch_summary: str = ""
    target_segment: str = ""
    expected_screen_gain: float | None = Field(default=None, allow_inf_nan=False, strict=True, ge=-1)
    expected_cut_us: float | None = Field(default=None, allow_inf_nan=False, strict=True)
    theoretical_floor_us: float | None = Field(default=None, allow_inf_nan=False, strict=True)


class ScreenDecision(BaseModel):
    passed: bool
    gain: float = 0.0
    metric_delta: str = ""
    reasons: list[str] = Field(default_factory=list)


class VerificationDecision(BaseModel):
    accepted: bool
    geomean_gain: float
    net_gate_ratio: float = 1.0
    paired_lcb_2se: float | None = None
    metric_delta: str = ""
    reasons: list[str] = Field(default_factory=list)


class Fa4ModelSpec(BaseModel, frozen=True, extra="forbid"):
    """Trusted, local single-file Qwen3 checkpoint and unpadded text workload."""

    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    layers: int = Field(strict=True, ge=1, le=256)
    prompt_ids: tuple[StrictInt, ...] = Field(min_length=2, max_length=512)
    steps: int = Field(default=4, strict=True, ge=2, le=64)


class Fa4ExecutionSpec(BaseModel, frozen=True, extra="forbid"):
    entrypoint: str = Field(
        pattern=r"^(xengine_worker|evokernels)(\.[a-zA-Z_][a-zA-Z_0-9]*)+:[a-zA-Z_][a-zA-Z_0-9]*$"
    )
    keys: int = Field(strict=True, ge=1, le=65536)
    mode: Literal["fp16", "bf16_causal"] = "fp16"
    batch_invariance: bool = Field(default=False, strict=True)
    model_check: Fa4ModelSpec | None = None
    query_heads: int = Field(default=1, strict=True, ge=1, le=128)
    kv_heads: int = Field(default=1, strict=True, ge=1, le=128)

    @model_validator(mode="after")
    def validate_heads(self) -> Fa4ExecutionSpec:
        if self.model_check is not None and min(self.model_check.prompt_ids) < 0:
            raise ValueError("expected nonnegative token IDs")
        if self.model_check is not None and self.mode != "bf16_causal":
            raise ValueError("Qwen3 dispatch requires bf16_causal")
        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads must be a multiple of kv_heads")
        return self


class XEngineRSITask(BaseModel):
    project_root: Path
    source_repo: Path
    evokernels_repo: Path | None = Field(
        default_factory=lambda: (
            Path(v).expanduser().resolve()
            if (v := os.environ.get("EVOLITH_EVOKERNELS_REPO", "").strip())
            else None
        )
    )
    auto_sync_accepted_branches: bool = Field(
        default_factory=lambda: (
            os.environ.get("EVOLITH_AUTO_SYNC_ENGINES", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        )
    )
    auto_sync_branch_prefix: str = "evolith/accepted-"
    baseline_sha: str = "HEAD"
    remote_user: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_USER", "ubuntu")
    )
    remote_host: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_HOST", "")
    )
    remote_root: str = "evolith-rsi"
    gpu_devices: str = Field(
        default_factory=lambda: os.environ.get(
            "EVOLITH_XENGINE_GPUS", "0,1,2,3,4,5,6,7"
        )
    )
    remote_rustup_root: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_RUSTUP_ROOT", "")
    )
    remote_sudo: bool = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_SUDO", "0") == "1"
    )
    hardware_profile: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_HW_PROFILE", "auto")
    )
    benchmark_profile: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_BENCH_PROFILE", "custom")
    )
    isolate_hw_state: bool = False
    enable_scout_probe: bool = False
    enable_second_order_distillation: bool = True
    enable_tree_search: bool = True
    max_repairs_per_candidate: int = Field(default=1, ge=0, le=3)
    divide_and_conquer: bool = False
    fanout: int = Field(default=1, ge=1, le=8)
    fanout_max_fix_attempts: int = Field(default=1, ge=0, le=2)
    fanout_min_phase_share: float = Field(default=0.05, ge=0.0, le=1.0)
    model_dir: str = Field(
        default_factory=lambda: os.environ.get(
            "EVOLITH_XENGINE_MODEL_DIR", "/models/DeepSeek-V4.1-Flash"
        )
    )
    model_id: str = "DeepSeek-V4.1-Flash"
    model_type: str = "deepseek_v41"
    parity_reference_json: str = "docs/benchmarks/phase3_vllm_greedy_reference.json"
    image: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_XENGINE_IMAGE", "vllm/vllm-openai:v0.31.0")
    )
    max_generations: int = Field(default=1, ge=1, le=100)
    max_changed_lines: int = Field(default=300, ge=1)
    complexity_free_lines: int = Field(default=120, ge=0)
    complexity_penalty_weight: float = Field(default=0.0002, ge=0.0)
    local_timeout_sec: int = Field(default=600, ge=1)
    remote_timeout_sec: int = Field(default=7200, ge=60)
    max_gpu_idle_mib: int = Field(default=32, ge=0)
    repeats: int = Field(default=4, ge=1)
    # Screen-stage benchmark repeats. Defaults to 1 (historical behavior: a single
    # measurement per tier). When ``screen_cv_threshold`` is set, this MUST be >= 2
    # so the dispersion early-stop has >1 sample to compute CV over; enforced by a
    # validator to prevent a silent no-op gate on real hardware.
    screen_repeats: int = Field(default=1, ge=1)
    min_geomean_gain: float = 0.03
    max_tier_throughput_regression: float = 0.03
    max_ttft_regression: float = 0.05
    max_tpot_regression: float = 0.05
    max_p99_itl_regression: float = 0.05
    max_vram_used_mib: float | None = Field(default=None, gt=0.0)
    max_p99_itl_ms: float | None = Field(default=None, gt=0.0)
    max_ttft_ms: float | None = Field(default=None, gt=0.0)
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS
    lossy_quality_gate: LossyQualityGateSpec | None = None
    lossy_quality_report_path: Path | None = None
    max_tier_cv: float = Field(default=0.10, ge=0.0)
    min_paired_se_z: float = Field(default=2.0, ge=0.0)
    max_screen_throughput_regression: float = 0.02
    max_screen_latency_regression: float = 0.08
    min_screen_gain: float | None = None
    # Optional early-stop dispersion guard at the screen stage. When set, a screen
    # tier whose throughput sample CV (pstdev/mean) exceeds this threshold is
    # rejected before committing ~60 minutes of 8xGPU interleaved verification.
    # ``None`` (default) preserves the historical behavior: CV is only enforced at the
    # verify stage via ``max_tier_cv``.
    screen_cv_threshold: float | None = Field(default=None, ge=0.0)
    hot_prescreen_script: Path | None = None
    min_hot_prescreen_speedup: float = Field(default=1.01, ge=0.0)
    allowed_output_params: tuple[str, ...] | None = None
    fa4_execution: Fa4ExecutionSpec | None = None
    fa4_inputs_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    max_reduction_depth: int = Field(default=8192, ge=1, le=65536)
    enable_tier0_prescreen: bool = False
    workbench_rpc_endpoint: str = ""
    tier0_min_speedup: float = Field(default=1.005, gt=0.0)
    tier0_rejection_audit_interval: int = Field(default=0, ge=0)
    enable_xengine_hot_reload: bool = False
    xengine_hot_reload_admin_url: str = ""
    xengine_hot_reload_public_url: str = ""
    xengine_hot_reload_api_key: str = ""
    stall_gate_contract_path: Path | None = None
    require_policy_execution_evidence: bool = False
    policy_target_ops: tuple[str, ...] = ()
    shadow_traffic_jsonl: Path | None = None
    agent_replay_contract: ReplayContract | None = None
    agent_replay_receipt_path: Path | None = None
    forced_replay_audit_path: Path | None = None
    forced_replay_spec: ForcedReplayGateSpec | None = None
    secondary_benchmark_profiles: tuple[str, ...] = ()
    gdrive_folder_id: str = Field(
        default_factory=lambda: os.environ.get("EVOLITH_GDRIVE_FOLDER_ID", "")
    )
    num_kv_pages: int = Field(default=2560, ge=64)
    max_pages_per_seq: int = Field(default=256, ge=16)
    max_step_tokens: int = Field(default=4096, ge=192)
    heartbeat_timeout_ms: int = Field(default=120_000, ge=1000)
    worker_env_overrides: dict[str, str] = Field(default_factory=dict)
    keep_remote_stage: bool = False
    enable_cuda_init_slot: bool = False
    cuda_init_slot_dir: str = "/tmp/evolith_cudaslot"
    cuda_init_slot_stagger_s: float = Field(default=10.0, ge=0.0)
    advisor_stall_trigger: int = Field(default=3, ge=1)
    mean_cold_verify_sec_estimate: float = Field(default=2700.0, gt=0.0)
    time_budget_sec: float | None = Field(default=None, gt=0.0)
    enable_lineage_memory: bool = True
    enable_knowledge_packs: bool = True
    state_dir_override: Path | None = None
    stock_noise_floor_path: Path | None = None
    sandbox_root: Path | None = None
    campaign: str = "none"
    propose_only: bool = False
    proposer_backend: str = "kimi"
    proposer_api_base: str = "http://127.0.0.1:8080/v1"
    proposer_model: str = "DeepSeek-V4.1-Flash"
    enable_self_host_rollout: bool = False
    self_host_rollout_max_latency_regression: float = Field(default=1.05, ge=0.5, le=2.0)
    enable_gpu_smoke: bool = False
    gpu_smoke_tests: tuple[str, ...] = (
        "worker/tests/test_shm_layout_parity.py",
        "worker/tests/test_p2p_probe.py",
    )
    premise_strike_limit: int = Field(default=2, ge=1)
    parity_prefill_chunk: int = Field(default=24, ge=1)
    max_cross_mode_logit_drift: float = Field(default=8.0, ge=0.0)
    screen_tiers: str = "in512_c1:1:8:512:64;in512_c32:32:64:512:64"
    verify_tiers: str = (
        "in512_c16:16:48:512:256;in512_c128:128:256:512:256;"
        "in1024_c32:32:200:1024:256;in1024_c128:128:400:1024:256"
    )
    pinned_spec_files: tuple[str, ...] = (
        "docs/benchmarks/phase3_vllm_greedy_reference.json",
        "scripts/prepare_sm120_overlay.sh",
        "crates/xe-kv/src/ledger.rs",
        "crates/xe-wire/src/lib.rs",
        "crates/xe-server/src/lib.rs",
        "worker/xengine_worker/shm_bridge.py",
        "worker/tests/test_shm_layout_parity.py",
    )
    allowed_roots: tuple[str, ...] = (
        "worker/xengine_worker/env_config.py",
        "worker/xengine_worker/cuda_driver.py",
        "worker/xengine_worker/kv_dram_tier.py",
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
        "worker/xengine_worker/runtime_loop.py",
        "worker/xengine_worker/p2p_probe.py",
        "worker/xengine_worker/spec_decode.py",
        "worker/xengine_worker/kernels_sm120",
        "worker/tests/test_spec_decode.py",
        "crates/xe-kv/src",
        "crates/xe-scheduler/src",
        "crates/xe-server/src/serve.rs",
        "crates/xe-server/src/serve",
    )

    @property
    def upstream_dir(self) -> Path:
        return self.project_root / "targets/xengine/upstream"

    @property
    def candidates_dir(self) -> Path:
        return self.project_root / "targets/xengine/candidates"

    @property
    def state_dir(self) -> Path:
        if self.state_dir_override is not None:
            return self.state_dir_override
        base = self.project_root / ".evolith/xengine-rsi"
        if self.isolate_hw_state and self.hardware_profile.strip().lower() not in ("", "auto"):
            from evolith.xengine.hardware import resolve_hardware_profile

            hw = resolve_hardware_profile(self.hardware_profile, state_dir=base)
            return base / hw.profile_id
        return base

    @property
    def baseline_cache_dir(self) -> Path:
        return self.state_dir / "baseline-cache"

    @property
    def distilled_guards_path(self) -> Path:
        return self.state_dir / "distilled_redteam_guards.json"

    @property
    def knowledge_dir(self) -> Path:
        return self.state_dir / "knowledge"

    @property
    def hot_screen_agreement_path(self) -> Path:
        return self.state_dir / "hot_screen_agreement.jsonl"

    @property
    def dead_symbols_path(self) -> Path:
        return self.state_dir / "dead_symbols.json"

    def resolved_hardware_profile(self):
        from evolith.xengine.hardware import resolve_hardware_profile

        return resolve_hardware_profile(
            self.hardware_profile, state_dir=self.project_root / ".evolith/xengine-rsi"
        )

    @model_validator(mode="after")
    def validate_tiers(self) -> XEngineRSITask:
        if self.fa4_execution is not None and self.fa4_execution.keys > self.max_reduction_depth:
            raise ValueError("FA4 execution exceeds max_reduction_depth")
        # Divide-and-Conquer (AV-5 × TKCC-4): enabling divide_and_conquer without an
        # explicit fanout defaults to 3 parallel phase workers; passing fanout > 1
        # automatically enables divide_and_conquer.
        if self.divide_and_conquer and "fanout" not in self.model_fields_set:
            self.fanout = 3
        if self.divide_and_conquer and self.fanout < 2:
            raise ValueError(
                "divide_and_conquer requires fanout >= 2 (use fanout=1 without divide_and_conquer for single-branch mode)"
            )
        if self.fanout > 1:
            self.divide_and_conquer = True
        # P4: screen CV early-stop needs >= 2 repeats to have a sample to measure.
        # Fail fast rather than silently no-op on real hardware (screen repeats=1 -> CV=0).
        if self.screen_cv_threshold is not None and self.screen_repeats < 2:
            raise ValueError(
                "screen_cv_threshold requires screen_repeats >= 2 "
                "(a single screen repeat yields CV=0 and would make the early-stop a no-op)"
            )
        # When P4 multi-repeat low-noise screening is active (CV <= 5%, calibrated <1% on
        # idle 8xGPU), tighten the default per-tier screen regression floor from 2% to 1%
        # unless the caller explicitly configured `max_screen_throughput_regression`.
        if (
            self.screen_repeats >= 2
            and self.screen_cv_threshold is not None
            and self.screen_cv_threshold <= 0.05
            and "max_screen_throughput_regression" not in self.model_fields_set
        ):
            self.max_screen_throughput_regression = 0.01
        if "allowed_roots" not in self.model_fields_set:
            hw_kernel_dir = self.resolved_hardware_profile().kernel_backend_dir.rstrip("/")
            if hw_kernel_dir and hw_kernel_dir != "worker/xengine_worker/kernels_sm120":
                self.allowed_roots = tuple(
                    hw_kernel_dir if root == "worker/xengine_worker/kernels_sm120" else root
                    for root in self.allowed_roots
                )
        bprof = self.benchmark_profile.strip().lower()
        if bprof and bprof != "custom":
            from evolith.xengine.hardware import resolve_benchmark_profile

            preset = resolve_benchmark_profile(bprof)
            if "screen_tiers" not in self.model_fields_set:
                self.screen_tiers = preset.screen_tiers
            if "verify_tiers" not in self.model_fields_set:
                self.verify_tiers = preset.verify_tiers
            if "num_kv_pages" not in self.model_fields_set:
                self.num_kv_pages = preset.num_kv_pages
            if "max_pages_per_seq" not in self.model_fields_set:
                self.max_pages_per_seq = preset.max_pages_per_seq
            if "max_step_tokens" not in self.model_fields_set:
                self.max_step_tokens = preset.max_step_tokens
            if "precision_track" not in self.model_fields_set:
                self.precision_track = preset.precision_track
            if "worker_env_overrides" not in self.model_fields_set and preset.env_overrides:
                self.worker_env_overrides = dict(preset.env_overrides)
        if self.precision_track == PrecisionTrack.CALIBRATED_LOSSY and self.lossy_quality_gate is None:
            self.lossy_quality_gate = LossyQualityGateSpec()
        banned_sim_keys = scan_banned_runtime_env(
            self.worker_env_overrides, reject_any_presence=True
        )
        if banned_sim_keys:
            raise ValueError(
                f"[Evolith-Env-01] Banned speculative-simulation env override(s) {banned_sim_keys} | "
                "simulated acceptance lengths or fake token forcing invalidate Ring-0 measurement integrity | "
                "Fix: remove all `*_SIMULATE_ACC_*` and `*_FAKE_SPEC_ACCEPT` keys from worker_env_overrides."
            )
        for env_key in self.worker_env_overrides:
            if not _ENV_KEY_RE.match(env_key) or env_key in _FORBIDDEN_ENV_KEYS:
                raise ValueError(
                    f"Forbidden or malformed worker_env_overrides key `{env_key}`"
                )
        if self.workbench_rpc_endpoint.strip():
            from evolith.core.hot_screen_rpc import parse_rpc_endpoint

            parse_rpc_endpoint(self.workbench_rpc_endpoint)
            if "enable_tier0_prescreen" not in self.model_fields_set:
                self.enable_tier0_prescreen = True

        if self.xengine_hot_reload_admin_url.strip():
            from evolith.core.xengine_hot_reload import normalize_http_base_url

            self.xengine_hot_reload_admin_url = normalize_http_base_url(
                self.xengine_hot_reload_admin_url
            )
            if "enable_xengine_hot_reload" not in self.model_fields_set:
                self.enable_xengine_hot_reload = True
        if self.xengine_hot_reload_public_url.strip():
            from evolith.core.xengine_hot_reload import normalize_http_base_url

            self.xengine_hot_reload_public_url = normalize_http_base_url(
                self.xengine_hot_reload_public_url
            )

        if (
            self.shadow_traffic_jsonl is not None
            and "verify_tiers" not in self.model_fields_set
        ):
            import json as _json

            from evolith.xengine.shadow_calibration import (
                ShadowRequestSample,
                synthesize_agent_verify_tiers,
            )

            samples: list[ShadowRequestSample] = []
            for raw_line in self.shadow_traffic_jsonl.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                obj = _json.loads(line)
                samples.append(
                    ShadowRequestSample(
                        cached_len=int(obj["cached_len"]),
                        uncached_len=int(obj["uncached_len"]),
                        output_len=int(obj["output_len"]),
                        concurrency=int(obj["concurrency"]),
                    )
                )
            dyn_tiers, _ = synthesize_agent_verify_tiers(samples)
            self.verify_tiers = dyn_tiers

        if self.allowed_output_params is not None:
            cleaned_out: list[str] = []
            for p_name in self.allowed_output_params:
                if not isinstance(p_name, str) or not p_name.strip():
                    raise ValueError(
                        "`allowed_output_params` entries must be non-empty parameter names"
                    )
                cleaned_out.append(p_name.strip())
            self.allowed_output_params = tuple(cleaned_out)

        public = {item.split(":", 1)[0] for item in self.screen_tiers.split(";") if item}
        hidden = {item.split(":", 1)[0] for item in self.verify_tiers.split(";") if item}
        if not public or not hidden:
            raise ValueError("screen and verify tiers must be non-empty")
        if public & hidden:
            raise ValueError("screen and verify tier labels must be disjoint")
        return self

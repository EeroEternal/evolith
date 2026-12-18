from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from evolith.hardware import resolve_ascend_910c_variant
from evolith.lab.contracts import StrictModel
from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target


class AscendDieCpuBinding(StrictModel):
    """Deterministic Atlas A3 (`DUAL_CHIP_CARD`) per-die CPU/IRQ/NUMA binding slice."""

    logical_die_id: int = Field(ge=0)
    card_id: int = Field(ge=0)
    chip_id: Literal[0, 1]
    numa_node: int = Field(ge=0)
    irq_cpus: tuple[int, int]
    worker_cpus: tuple[int, ...]
    acl_thread_cpu: int = Field(ge=0)
    release_thread_cpu: int = Field(ge=0)


def build_ascend_a3_cpu_binding_plan(
    num_dies: int = 16,
    total_cpus: int = 192,
    *,
    numa_nodes: int = 2,
    min_cpus_per_npu: int = 5,
) -> tuple[AscendDieCpuBinding, ...]:
    """Build a deterministic `GLOBAL_SLICE` dual-die CPU/IRQ/NUMA binding plan for Atlas A3.

    Mirrors `vllm-ascend`'s A3 `GLOBAL_SLICE` + `DUAL_CHIP_CARD` (`card=die//2, chip=die%2`)
    layout to prevent multi-DP process contention and cold-container AB/BA CV drift.
    """
    if num_dies <= 0:
        raise ValueError(f"num_dies must be >= 1, got {num_dies}")
    if numa_nodes <= 0:
        raise ValueError(f"numa_nodes must be >= 1, got {numa_nodes}")
    if min_cpus_per_npu < 5:
        raise ValueError(
            "Atlas A3 requires >= 5 CPUs per NPU die (2 IRQ + >=1 main + acl + release threads)"
        )
    required_cpus = num_dies * min_cpus_per_npu
    if total_cpus < required_cpus:
        raise ValueError(
            f"Insufficient host CPUs for Atlas A3 GLOBAL_SLICE binding: "
            f"have {total_cpus}, need >= {required_cpus} ({num_dies} dies x {min_cpus_per_npu})"
        )

    cpus_per_die = total_cpus // num_dies
    dies_per_numa = max(1, (num_dies + numa_nodes - 1) // numa_nodes)
    plan: list[AscendDieCpuBinding] = []
    for die in range(num_dies):
        lo = die * cpus_per_die
        hi = lo + cpus_per_die
        cpu_slice = list(range(lo, hi))
        irq_cpus = (cpu_slice[0], cpu_slice[1])
        acl_cpu = cpu_slice[-2]
        release_cpu = cpu_slice[-1]
        worker_cpus = tuple(cpu_slice[2:-2])
        chip: Literal[0, 1] = 1 if (die % 2) == 1 else 0
        plan.append(
            AscendDieCpuBinding(
                logical_die_id=die,
                card_id=die // 2,
                chip_id=chip,
                numa_node=min(numa_nodes - 1, die // dies_per_numa),
                irq_cpus=irq_cpus,
                worker_cpus=worker_cpus,
                acl_thread_cpu=acl_cpu,
                release_thread_cpu=release_cpu,
            )
        )
    return tuple(plan)


class Ascend910CPolicy(StrictModel):
    """Bounded, typed Huawei Ascend 910C (Atlas A3 / CANN 9.3) runtime policy for `xengine`."""

    version: Literal[1] = 1
    precision_track: Literal["lossless", "calibrated_lossy"] = "lossless"
    soc_variant: Literal["auto", "ascend910_9362", "ascend910_9392"] = "auto"
    dp_size: Literal[1, 2, 4] = 4
    enable_ascendc_ops: bool = True
    enable_megamoe: bool = True
    enable_megamoe_w4a8: bool = True
    enable_megamoe_shared_fusion: bool = False
    w8a8_attn: Literal["auto", "on", "off"] = "auto"
    aux_stream_aiv_cap: int | None = Field(default=None, ge=8, le=40)
    enable_weight_nz: bool = True
    enable_engram_cpu_offload: bool = False
    enable_kv_c8_quant: bool = False
    enable_kv_turboquant_4bit: bool = False
    graph_tiers: tuple[int, ...] | None = None
    pytorch_npu_alloc_conf: str = "expandable_segments:True"
    task_queue_enable: Literal[0, 1, 2] = 1
    hccl_buffsize_mb: int = Field(default=512, ge=128, le=2048)
    cpu_binding_mode: Literal["global_slice", "off"] = "global_slice"

    @model_validator(mode="after")
    def _enforce_ascend_910c_invariants(self) -> Ascend910CPolicy:
        if self.enable_megamoe_shared_fusion:
            raise ValueError(
                "enable_megamoe_shared_fusion=True is forbidden on Ascend 910C (arch22 / CANN 9.3): "
                "aclnnMegaMoe silently zeroes fused shared-expert outputs"
            )
        if (
            self.enable_kv_c8_quant or self.enable_kv_turboquant_4bit
        ) and self.precision_track != "calibrated_lossy":
            raise ValueError(
                "Lossy KV quantization (enable_kv_c8_quant / enable_kv_turboquant_4bit) "
                "requires precision_track='calibrated_lossy'"
            )
        if self.aux_stream_aiv_cap is not None and self.soc_variant != "auto":
            variant = resolve_ascend_910c_variant(self.soc_variant)
            if self.aux_stream_aiv_cap > variant.aux_stream_aiv_cap:
                raise ValueError(
                    f"aux_stream_aiv_cap={self.aux_stream_aiv_cap} exceeds safe limit "
                    f"{variant.aux_stream_aiv_cap} for {variant.soc_name} "
                    f"({variant.aiv_cores} AIV cores; requires <= aiv_cores - 8)"
                )
        if self.graph_tiers is not None:
            if not self.graph_tiers or any(t <= 0 or t > 65536 for t in self.graph_tiers):
                raise ValueError("graph_tiers must be non-empty positive integers <= 65536")
            if list(self.graph_tiers) != sorted(set(self.graph_tiers)):
                raise ValueError("graph_tiers must be strictly ascending without duplicates")
        return self

    def resolved_w8a8_attn(self) -> str:
        if self.w8a8_attn != "auto":
            return self.w8a8_attn
        if self.soc_variant == "auto":
            return "auto"
        variant = resolve_ascend_910c_variant(self.soc_variant)
        return "on" if variant.default_w8a8_attn else "off"

    def to_worker_policy_dict(self) -> dict[str, int | str | bool]:
        out: dict[str, int | str | bool] = {
            "soc_variant": self.soc_variant,
            "dp_size": self.dp_size,
            "enable_ascendc_ops": int(self.enable_ascendc_ops),
            "enable_megamoe": int(self.enable_megamoe),
            "enable_megamoe_w4a8": int(self.enable_megamoe_w4a8),
            "enable_megamoe_shared_fusion": int(self.enable_megamoe_shared_fusion),
            "w8a8_attn": self.resolved_w8a8_attn(),
            "enable_weight_nz": int(self.enable_weight_nz),
            "enable_engram_cpu_offload": int(self.enable_engram_cpu_offload),
            "enable_kv_c8_quant": int(self.enable_kv_c8_quant),
            "enable_kv_turboquant_4bit": int(self.enable_kv_turboquant_4bit),
            "task_queue_enable": self.task_queue_enable,
            "hccl_buffsize_mb": self.hccl_buffsize_mb,
            "cpu_binding_mode": self.cpu_binding_mode,
        }
        if self.aux_stream_aiv_cap is not None:
            out["aux_stream_aiv_cap"] = self.aux_stream_aiv_cap
        if self.graph_tiers is not None:
            out["graph_tiers"] = ",".join(str(t) for t in self.graph_tiers)
        return out

    def to_worker_env_dict(self) -> dict[str, str]:
        env_map: dict[str, str] = {
            "XENGINE_BACKEND": "ascend",
            "XENGINE_ASCEND_DP_SIZE": str(self.dp_size),
            "XENGINE_ASCEND_ENABLE_ASCENDC_OPS": str(int(self.enable_ascendc_ops)),
            "XENGINE_ASCEND_MEGA_MOE": str(int(self.enable_megamoe)),
            "XENGINE_ASCEND_MEGA_W4A8": str(int(self.enable_megamoe_w4a8)),
            "XENGINE_ASCEND_MEGAMOE_SHARED_FUSION": "0",
            "XENGINE_ASCEND_W8A8_ATTN": self.resolved_w8a8_attn(),
            "XENGINE_ASCEND_USE_NZ_WEIGHTS": str(int(self.enable_weight_nz)),
            "XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD": str(int(self.enable_engram_cpu_offload)),
            "XENGINE_ASCEND_KV_C8_QUANT": str(int(self.enable_kv_c8_quant)),
            "PYTORCH_NPU_ALLOC_CONF": self.pytorch_npu_alloc_conf,
            "TASK_QUEUE_ENABLE": str(self.task_queue_enable),
            "HCCL_BUFFSIZE": str(self.hccl_buffsize_mb),
        }
        if self.aux_stream_aiv_cap is not None:
            env_map["XENGINE_ASCEND_AUX_AIV_CAP"] = str(self.aux_stream_aiv_cap)
        if self.graph_tiers is not None:
            env_map["XENGINE_ASCEND_GRAPH_TIERS"] = ",".join(str(t) for t in self.graph_tiers)
        if self.enable_kv_turboquant_4bit:
            env_map["XENGINE_ASCEND_KV_TURBOQUANT_4BIT"] = "1"
        return env_map


class Ascend950PRPolicy(StrictModel):
    """Bounded, typed Huawei Ascend 950PR (Atlas A5 / arch35 / CANN 9.2+) runtime policy.

    Separates 950PR (`dav_3510`, 28 AIC / 56 AIV, 84 GiB HBM, native MXFP8/MXFP4,
    Hardware `CCU_SCHED`) from inherited 910C (`arch22`) restrictions while preserving
    all 910C safeguards on `Ascend910CPolicy`.
    """

    version: Literal[1] = 1
    precision_track: Literal["lossless", "calibrated_lossy"] = "lossless"
    soc_variant: Literal["auto", "ascend950pr_957c"] = "auto"
    dp_size: Literal[1, 2, 4] = 2
    ep_size: Literal[1, 2, 4, 8, 16] = 8
    enable_ascendc_ops: bool = True
    enable_megamoe: bool = True
    enable_megamoe_w4a8: bool = True
    enable_megamoe_shared_fusion: bool = True
    enable_native_mxfp8_dense: bool = True
    enable_native_mxfp4_gmm: bool = True
    enable_ep8_sp_moe: bool = True
    ep8_sp_moe_min_rows: int = Field(default=32, ge=16, le=4096)
    hccl_op_expansion_mode: Literal["AUTO", "AIV", "CCU_SCHED", "CCU_MS", "AI_CPU"] = "CCU_SCHED"
    sparse_attn_backend: Literal["auto", "eager_bf16", "ascendc"] = "auto"
    w8a8_attn: Literal["auto", "on", "off"] = "off"
    aux_stream_aiv_cap: int | None = Field(default=None, ge=8, le=48)
    max_prefill_chunk: int = Field(default=2048, ge=256, le=8192)
    max_spec_batch_size: int = Field(default=0, ge=0, le=256)
    num_speculative_tokens: int = Field(default=4, ge=0, le=7)
    spec_high_batch_threshold: int = Field(default=0, ge=0, le=256)
    spec_high_batch_tokens: int = Field(default=0, ge=0, le=7)
    enable_weight_nz: bool = True
    enable_engram_cpu_offload: bool = False
    enable_kv_c8_quant: bool = False
    enable_kv_turboquant_4bit: bool = False
    graph_tiers: tuple[int, ...] | None = None
    pytorch_npu_alloc_conf: str = "expandable_segments:True"
    task_queue_enable: Literal[0, 1, 2] = 1
    hccl_buffsize_mb: int = Field(default=128, ge=128, le=2048)
    cpu_binding_mode: Literal["global_slice", "off"] = "global_slice"

    @model_validator(mode="after")
    def _enforce_ascend_950pr_invariants(self) -> Ascend950PRPolicy:
        if (
            self.enable_kv_c8_quant or self.enable_kv_turboquant_4bit
        ) and self.precision_track != "calibrated_lossy":
            raise ValueError(
                "Lossy KV quantization (enable_kv_c8_quant / enable_kv_turboquant_4bit) "
                "requires precision_track='calibrated_lossy'"
            )
        if (self.spec_high_batch_threshold > 0) != (self.spec_high_batch_tokens > 0):
            raise ValueError(
                "spec_high_batch_threshold and spec_high_batch_tokens must both be > 0 when enabled"
            )
        if self.spec_high_batch_tokens > 0:
            if self.num_speculative_tokens == 0:
                raise ValueError("spec_high_batch_tokens requires num_speculative_tokens > 0")
            if self.spec_high_batch_tokens > self.num_speculative_tokens:
                raise ValueError("spec_high_batch_tokens must be <= num_speculative_tokens")
        if self.graph_tiers is not None:
            if not self.graph_tiers or any(t <= 0 or t > 65536 for t in self.graph_tiers):
                raise ValueError("graph_tiers must be non-empty positive integers <= 65536")
            if list(self.graph_tiers) != sorted(set(self.graph_tiers)):
                raise ValueError("graph_tiers must be strictly ascending without duplicates")
        return self

    def resolved_w8a8_attn(self) -> str:
        if self.w8a8_attn != "auto":
            return self.w8a8_attn
        return "off"

    def to_worker_policy_dict(self) -> dict[str, int | str | bool]:
        out: dict[str, int | str | bool] = {
            "soc_variant": self.soc_variant,
            "dp_size": self.dp_size,
            "ep_size": self.ep_size,
            "enable_ascendc_ops": int(self.enable_ascendc_ops),
            "enable_megamoe": int(self.enable_megamoe),
            "enable_megamoe_w4a8": int(self.enable_megamoe_w4a8),
            "enable_megamoe_shared_fusion": int(self.enable_megamoe_shared_fusion),
            "enable_native_mxfp8_dense": int(self.enable_native_mxfp8_dense),
            "enable_native_mxfp4_gmm": int(self.enable_native_mxfp4_gmm),
            "enable_ep8_sp_moe": int(self.enable_ep8_sp_moe),
            "ep8_sp_moe_min_rows": self.ep8_sp_moe_min_rows,
            "hccl_op_expansion_mode": self.hccl_op_expansion_mode,
            "sparse_attn_backend": self.sparse_attn_backend,
            "w8a8_attn": self.resolved_w8a8_attn(),
            "max_prefill_chunk": self.max_prefill_chunk,
            "max_spec_batch_size": self.max_spec_batch_size,
            "num_speculative_tokens": self.num_speculative_tokens,
            "spec_high_batch_threshold": self.spec_high_batch_threshold,
            "spec_high_batch_tokens": self.spec_high_batch_tokens,
            "enable_weight_nz": int(self.enable_weight_nz),
            "enable_engram_cpu_offload": int(self.enable_engram_cpu_offload),
            "enable_kv_c8_quant": int(self.enable_kv_c8_quant),
            "enable_kv_turboquant_4bit": int(self.enable_kv_turboquant_4bit),
            "task_queue_enable": self.task_queue_enable,
            "hccl_buffsize_mb": self.hccl_buffsize_mb,
            "cpu_binding_mode": self.cpu_binding_mode,
        }
        if self.aux_stream_aiv_cap is not None:
            out["aux_stream_aiv_cap"] = self.aux_stream_aiv_cap
        if self.graph_tiers is not None:
            out["graph_tiers"] = ",".join(str(t) for t in self.graph_tiers)
        return out

    def to_worker_env_dict(self) -> dict[str, str]:
        env_map: dict[str, str] = {
            "XENGINE_BACKEND": "ascend",
            "XENGINE_ASCEND_DP_SIZE": str(self.dp_size),
            "XENGINE_ASCEND_EP_SIZE": str(self.ep_size),
            "XENGINE_ASCEND_ENABLE_ASCENDC_OPS": str(int(self.enable_ascendc_ops)),
            "XENGINE_ASCEND_MEGA_MOE": str(int(self.enable_megamoe)),
            "XENGINE_ASCEND_MEGA_W4A8": str(int(self.enable_megamoe_w4a8)),
            "XENGINE_ASCEND_MEGA_SHARED_FUSION": str(int(self.enable_megamoe_shared_fusion)),
            "XENGINE_ASCEND_MXFP8_DENSE": str(int(self.enable_native_mxfp8_dense)),
            "XENGINE_ASCEND_MXFP4_GMM": str(int(self.enable_native_mxfp4_gmm)),
            "XENGINE_ASCEND_EP8_SP_MOE": str(int(self.enable_ep8_sp_moe)),
            "XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS": str(self.ep8_sp_moe_min_rows),
            "XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE": self.hccl_op_expansion_mode,
            "XENGINE_ASCEND_SPARSE_ATTN_BACKEND": self.sparse_attn_backend,
            "XENGINE_ASCEND_W8A8_ATTN": self.resolved_w8a8_attn(),
            "XENGINE_ASCEND_USE_NZ_WEIGHTS": str(int(self.enable_weight_nz)),
            "XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD": str(int(self.enable_engram_cpu_offload)),
            "XENGINE_ASCEND_KV_C8_QUANT": str(int(self.enable_kv_c8_quant)),
            "XENGINE_ASCEND_KV_FP8": str(int(self.enable_kv_c8_quant)),
            "XENGINE_MAX_PREFILL_CHUNK": str(self.max_prefill_chunk),
            "XENGINE_NUM_SPEC_TOKENS": str(self.num_speculative_tokens),
            "PYTORCH_NPU_ALLOC_CONF": self.pytorch_npu_alloc_conf,
            "TASK_QUEUE_ENABLE": str(self.task_queue_enable),
            "HCCL_BUFFSIZE": str(self.hccl_buffsize_mb),
        }
        if self.num_speculative_tokens == 0:
            env_map["XENGINE_SPEC_METHOD"] = "none"
        if self.max_spec_batch_size > 0:
            env_map["XENGINE_MAX_SPEC_BATCH_SIZE"] = str(self.max_spec_batch_size)
        if self.spec_high_batch_threshold > 0 and self.spec_high_batch_tokens > 0:
            env_map["XENGINE_SPEC_HIGH_BATCH_THRESHOLD"] = str(self.spec_high_batch_threshold)
            env_map["XENGINE_SPEC_HIGH_BATCH_TOKENS"] = str(self.spec_high_batch_tokens)
        if self.aux_stream_aiv_cap is not None:
            env_map["XENGINE_ASCEND_AUX_AIV_CAP"] = str(self.aux_stream_aiv_cap)
        if self.graph_tiers is not None:
            env_map["XENGINE_ASCEND_GRAPH_TIERS"] = ",".join(str(t) for t in self.graph_tiers)
        if self.enable_kv_turboquant_4bit:
            env_map["XENGINE_ASCEND_KV_TURBOQUANT_4BIT"] = "1"
        return env_map


ASCEND_910C_DSV41_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="huawei_ascend_910c",
        model_family="deepseek_v41",
        supported_operator_families=(
            "moe_experts",
            "sparse_attn",
            "mhc_mixes",
            "hccs_p2p_collectives",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Ascend910CPolicy",
    )
)

ASCEND_910C_QWEN38_FLASH_NEXT_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="huawei_ascend_910c",
        model_family="qwen38_flash_next",
        supported_operator_families=(
            "moe_experts",
            "gdn_recurrent",
            "qsa_sparse_attn",
            "hyper_connections",
            "ple_ngram_embedding",
            "attn_qkv_o_proj",
            "allreduce",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Ascend910CPolicy",
    )
)

ASCEND_950PR_DSV41_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="huawei_ascend_950pr",
        model_family="deepseek_v41",
        supported_operator_families=(
            "moe_experts",
            "sparse_attn",
            "mhc_mixes",
            "hccs_p2p_collectives",
            "mxfp8_mxfp4_quant",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Ascend950PRPolicy",
    )
)

ASCEND_950PR_QWEN4_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="huawei_ascend_950pr",
        model_family="qwen4_moe",
        supported_operator_families=(
            "moe_experts",
            "gdn_recurrent",
            "qsa_sparse_attn",
            "hyper_connections",
            "ple_ngram_embedding",
            "mxfp8_mxfp4_quant",
            "attn_qkv_o_proj",
            "allreduce",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Ascend950PRPolicy",
    )
)

__all__ = [
    "ASCEND_910C_DSV41_TARGET",
    "ASCEND_910C_QWEN38_FLASH_NEXT_TARGET",
    "ASCEND_950PR_DSV41_TARGET",
    "ASCEND_950PR_QWEN4_TARGET",
    "Ascend910CPolicy",
    "Ascend950PRPolicy",
    "AscendDieCpuBinding",
    "build_ascend_a3_cpu_binding_plan",
]

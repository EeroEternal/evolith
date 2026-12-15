"""Hygon DCU BW1000 (`gfx936` / DTK 26.10 / HSW) zstep target registrations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target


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
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        ),
        evolution_mode="source_evolution",
        entrypoint="evolith.targets.zstep.dcu:DcuBW1000Policy",
        supported_precision_tracks=("lossless",),
        policy_schema="DcuBW1000Policy",
    )
)

DCU_BW1000_DSV41_TARGET = register_target(
    TargetRegistration(
        engine="zstep",
        hardware="hygon_dcu_bw1000",
        model_family="deepseek_v41",
        supported_operator_families=(
            "hsw_p2p_allreduce",
            "wave64_skinny_gemv",
            "fp8_mxfp4_lds_lut_dequant",
            "moe_experts",
            "mla_decode",
            "rmsnorm_swiglu_rope",
        ),
        evolution_mode="source_evolution",
        entrypoint="evolith.targets.zstep.dcu:DcuBW1000Policy",
        supported_precision_tracks=("lossless",),
        policy_schema="DcuBW1000Policy",
    )
)

__all__ = [
    "DCU_BW1000_DSV41_TARGET",
    "DCU_BW1000_QWEN35_TARGET",
    "DCU_BW1000_QWEN4_TARGET",
    "DcuBW1000Policy",
]

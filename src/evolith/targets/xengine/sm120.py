from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from evolith.lab.contracts import StrictModel
from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target


class Sm120Policy(StrictModel):
    """Bounded, typed NVIDIA SM120 runtime & FlashInfer attention policy for `xengine`."""

    version: Literal[1] = 1
    precision_track: Literal["lossless", "calibrated_lossy"] = "lossless"
    enable_b12x: bool = True
    b12x_autotune: bool = True
    enable_sm120_dsa_decode: bool = True
    enable_sm120_candidate_mqa: bool = True
    enable_topk_canon: bool = True
    enable_sm12x_mega_gate: bool = True
    mega_gate_min_tokens: int = Field(default=1, ge=1, le=4096)
    mega_gate_enable_pdl: bool = False
    enable_sm120_mhc_overlap: bool = True
    enable_sm120_fuse_mhc_ar: bool = True
    enable_sm120_mla_rope_prefetch: bool = True
    shm_enable_pxb_p2p: bool = True
    shm_pxb_bfp_mode: Literal[0, 1, 2] = 1
    shm_max_ar_numel: int | None = Field(default=None, ge=0)
    shm_max_ag_numel: int | None = Field(default=None, ge=0)
    prefill_tbo_min_tokens: int = Field(default=6144, ge=0)
    prefill_tbo_ar_blocks: int = Field(default=24, ge=1, le=64)
    qwen_enable_fused_gdn: bool = True
    qwen_gdn_decode_mode: Literal["auto", "cluster2", "split_2op", "split_3op"] = "auto"
    sm120_fp8_fmha_zero_c_qk: bool = True
    sm120_fp8_fmha_score_recycling: bool = False
    sm120_nvfp4_attention_enabled: bool = False
    sm120_nvfp4_legacy_preprocess: bool = False
    hy4_enable_fused_ihc: bool = True
    hy4_enable_engram_host_offload: bool = True
    hy4_enable_clamped_latent_moe: bool = True

    @model_validator(mode="after")
    def _enforce_precision_boundary(self) -> Sm120Policy:
        if self.sm120_nvfp4_attention_enabled and self.precision_track != "calibrated_lossy":
            raise ValueError(
                "sm120_nvfp4_attention_enabled=True requires precision_track='calibrated_lossy' "
                "(lossy NVFP4 attention is forbidden on the lossless track)"
            )
        return self

    def to_worker_policy_dict(self) -> dict[str, int | str | bool]:
        out: dict[str, int | str | bool] = {
            "enable_b12x": int(self.enable_b12x),
            "b12x_autotune": int(self.b12x_autotune),
            "enable_sm120_dsa_decode": int(self.enable_sm120_dsa_decode),
            "enable_sm120_candidate_mqa": int(self.enable_sm120_candidate_mqa),
            "enable_topk_canon": int(self.enable_topk_canon),
            "enable_sm12x_mega_gate": int(self.enable_sm12x_mega_gate),
            "mega_gate_min_tokens": self.mega_gate_min_tokens,
            "mega_gate_enable_pdl": int(self.mega_gate_enable_pdl),
            "enable_sm120_mhc_overlap": int(self.enable_sm120_mhc_overlap),
            "enable_sm120_fuse_mhc_ar": int(self.enable_sm120_fuse_mhc_ar),
            "enable_sm120_mla_rope_prefetch": int(self.enable_sm120_mla_rope_prefetch),
            "shm_enable_pxb_p2p": int(self.shm_enable_pxb_p2p),
            "shm_pxb_bfp_mode": self.shm_pxb_bfp_mode,
            "prefill_tbo_min_tokens": self.prefill_tbo_min_tokens,
            "prefill_tbo_ar_blocks": self.prefill_tbo_ar_blocks,
            "qwen_enable_fused_gdn": int(self.qwen_enable_fused_gdn),
            "qwen_gdn_decode_mode": self.qwen_gdn_decode_mode,
            "sm120_fp8_fmha_zero_c_qk": int(self.sm120_fp8_fmha_zero_c_qk),
            "sm120_fp8_fmha_score_recycling": int(self.sm120_fp8_fmha_score_recycling),
            "sm120_nvfp4_legacy_preprocess": int(self.sm120_nvfp4_legacy_preprocess),
            "hy4_enable_fused_ihc": int(self.hy4_enable_fused_ihc),
            "hy4_enable_engram_host_offload": int(self.hy4_enable_engram_host_offload),
            "hy4_enable_clamped_latent_moe": int(self.hy4_enable_clamped_latent_moe),
        }
        if self.shm_max_ar_numel is not None:
            out["shm_max_ar_numel"] = self.shm_max_ar_numel
        if self.shm_max_ag_numel is not None:
            out["shm_max_ag_numel"] = self.shm_max_ag_numel
        return out

    def to_worker_env_dict(self) -> dict[str, str]:
        env_map: dict[str, str] = {
            "XENGINE_ENABLE_B12X": str(int(self.enable_b12x)),
            "XENGINE_B12X_AUTOTUNE": str(int(self.b12x_autotune)),
            "XENGINE_ENABLE_SM120_DSA_DECODE": str(int(self.enable_sm120_dsa_decode)),
            "XENGINE_ENABLE_SM120_CANDIDATE_MQA": str(int(self.enable_sm120_candidate_mqa)),
            "XENGINE_ENABLE_TOPK_CANON": str(int(self.enable_topk_canon)),
            "XENGINE_ENABLE_SM12X_MEGA_GATE": str(int(self.enable_sm12x_mega_gate)),
            "XENGINE_MEGA_GATE_MIN_TOKENS": str(self.mega_gate_min_tokens),
            "XENGINE_MEGA_GATE_ENABLE_PDL": str(int(self.mega_gate_enable_pdl)),
            "XENGINE_ENABLE_SM120_MHC_OVERLAP": str(int(self.enable_sm120_mhc_overlap)),
            "XENGINE_ENABLE_SM120_FUSE_MHC_AR": str(int(self.enable_sm120_fuse_mhc_ar)),
            "XENGINE_ENABLE_SM120_MLA_ROPE_PREFETCH": str(
                int(self.enable_sm120_mla_rope_prefetch)
            ),
            "XENGINE_SHM_ENABLE_PXB_P2P": str(int(self.shm_enable_pxb_p2p)),
            "XENGINE_SHM_ENABLE_PXB_BFP": str(self.shm_pxb_bfp_mode),
            "XENGINE_PREFILL_TBO_MIN_TOKENS": str(self.prefill_tbo_min_tokens),
            "XENGINE_PREFILL_TBO_AR_BLOCKS": str(self.prefill_tbo_ar_blocks),
            "XENGINE_QWEN_ENABLE_FUSED_GDN": str(int(self.qwen_enable_fused_gdn)),
            "XENGINE_QWEN_GDN_DECODE_MODE": self.qwen_gdn_decode_mode,
            "XENGINE_SM120_FP8_FMHA_ZERO_C_QK": str(int(self.sm120_fp8_fmha_zero_c_qk)),
            "XENGINE_SM120_FP8_FMHA_SCORE_RECYCLING": str(
                int(self.sm120_fp8_fmha_score_recycling)
            ),
            "XENGINE_SM120_NVFP4_LEGACY_PREPROCESS": str(
                int(self.sm120_nvfp4_legacy_preprocess)
            ),
            "PRIMS_FMHA_ENABLE_CROSS_TILE_SCORE_RECYCLING": str(
                int(self.sm120_fp8_fmha_score_recycling)
            ),
            "FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS": str(
                int(self.sm120_nvfp4_legacy_preprocess)
            ),
            "XENGINE_HY4_ENABLE_FUSED_IHC": str(int(self.hy4_enable_fused_ihc)),
            "XENGINE_HY4_ENGRAM_HOST_OFFLOAD": str(int(self.hy4_enable_engram_host_offload)),
            "XENGINE_HY4_CLAMPED_LATENT_MOE": str(int(self.hy4_enable_clamped_latent_moe)),
        }
        if self.shm_max_ar_numel is not None:
            env_map["XENGINE_SHM_MAX_AR_NUMEL"] = str(self.shm_max_ar_numel)
        if self.shm_max_ag_numel is not None:
            env_map["XENGINE_SHM_MAX_AG_NUMEL"] = str(self.shm_max_ag_numel)
        return env_map


SM120_DSV41_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="nvidia_sm120",
        model_family="deepseek_v41",
        supported_operator_families=(
            "moe_experts",
            "sparse_attn",
            "mhc_mixes",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Sm120Policy",
    )
)

SM120_QWEN35_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="nvidia_sm120",
        model_family="qwen35_moe",
        supported_operator_families=(
            "moe_experts",
            "gdn_recurrent",
            "attn_qkv_o_proj",
            "allreduce",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Sm120Policy",
    )
)

SM120_QWEN4_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="nvidia_sm120",
        model_family="qwen4_moe",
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
        policy_schema="Sm120Policy",
    )
)

SM120_HY4_FLASH_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="nvidia_sm120",
        model_family="hy4_flash",
        supported_operator_families=(
            "latent_moe_experts",
            "sparse_attn",
            "swa_mla_attn",
            "ihc_mixes",
            "engram_ngram_memory",
            "compressed_indexer",
            "allreduce",
            "lm_head",
        ),
        evolution_mode="hybrid",
        entrypoint="evolith.xengine.loop",
        supported_precision_tracks=("lossless", "calibrated_lossy"),
        policy_schema="Sm120Policy",
    )
)

__all__ = [
    "SM120_DSV41_TARGET",
    "SM120_HY4_FLASH_TARGET",
    "SM120_QWEN35_TARGET",
    "SM120_QWEN4_TARGET",
    "Sm120Policy",
]

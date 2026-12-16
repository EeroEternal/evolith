from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionGeometrySpec:
    """Operator-level attention head geometry governing register footprint and tile fusion."""

    attention_kind: str = "gqa"  # "mla_sparse_swa" | "hybrid_gdn_gqa" | "gqa" | "mha"
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 0
    v_head_dim: int = 128
    has_compressed_kv_latent: bool = False

    @property
    def total_qk_head_dim(self) -> int:
        return int(self.qk_nope_head_dim + self.qk_rope_head_dim)


@dataclass(frozen=True)
class ModelFamilySpec:
    """Architecture-level operator inventory and serving metadata for a model family."""

    name: str
    architecture: str
    operator_families: tuple[str, ...]
    default_speculative_method: str
    default_num_spec_tokens: int
    page_block_tokens: int
    parity_prompt_ids: tuple[int, ...] = (671, 6102, 294, 8760, 344)
    attention_geometry: AttentionGeometrySpec = AttentionGeometrySpec()
    primitive_ids: tuple[str, ...] = ()


_MODEL_REGISTRY: dict[str, ModelFamilySpec] = {}


def register_model_family(spec: ModelFamilySpec) -> ModelFamilySpec:
    _MODEL_REGISTRY[spec.name] = spec
    return spec


def get_model_family(name: str) -> ModelFamilySpec:
    if name not in _MODEL_REGISTRY:
        available = sorted(_MODEL_REGISTRY)
        raise KeyError(f"Unknown model family {name!r}; available: {available}")
    return _MODEL_REGISTRY[name]


def list_model_families() -> list[ModelFamilySpec]:
    return [_MODEL_REGISTRY[k] for k in sorted(_MODEL_REGISTRY)]


register_model_family(
    ModelFamilySpec(
        name="deepseek_v41",
        architecture="DeepSeek-V4.1-Flash (MLA/SparseAttn + MXFP4 MoE + mHC + Engram)",
        operator_families=(
            "moe_experts",
            "sparse_attn",
            "mhc_mixes",
            "icn_allreduce",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "lm_head",
        ),
        default_speculative_method="dspark",
        default_num_spec_tokens=5,
        page_block_tokens=128,
        attention_geometry=AttentionGeometrySpec(
            attention_kind="mla_sparse_swa",
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            v_head_dim=512,
            has_compressed_kv_latent=True,
        ),
        primitive_ids=(
            "gemm.fp8_e4m3_block128.bf16_out",
            "gemm.grouped_moe_fp8_e4m3_block128.bf16_out",
            "norm.rmsnorm_mxfp8_group32",
            "rope.interleaved_fp32_pairs",
            "attn.mla_absorbed_latent",
            "hc4.widen_streams_4x",
            "hc4.mhc_sinkhorn",
        ),
    )
)

register_model_family(
    ModelFamilySpec(
        name="qwen35_moe",
        architecture="Qwen3.5 MoE (GatedDeltaNet + MoE + MTP)",
        operator_families=(
            "moe_experts",
            "gdn_recurrent",
            "attn_qkv_o_proj",
            "allreduce",
            "lm_head",
        ),
        default_speculative_method="mtp",
        default_num_spec_tokens=3,
        page_block_tokens=16,
        attention_geometry=AttentionGeometrySpec(
            attention_kind="hybrid_gdn_gqa",
            qk_nope_head_dim=256,
            qk_rope_head_dim=0,
            v_head_dim=256,
            has_compressed_kv_latent=False,
        ),
        primitive_ids=(
            "gemm.fp8_e4m3_block128.bf16_out",
            "gemm.grouped_moe_fp8_e4m3_block128.bf16_out",
            "norm.rmsnorm_gemma_unit_offset",
            "rope.neox_half_rotary_fp32",
        ),
    )
)

register_model_family(
    ModelFamilySpec(
        name="qwen35_dense",
        architecture="Qwen3.5 Dense Hybrid (GatedDeltaNet + Gated GQA + Dense SwiGLU)",
        operator_families=(
            "gdn_recurrent",
            "attn_qkv_o_proj",
            "dense_mlp",
            "allreduce",
            "lm_head",
        ),
        default_speculative_method="none",
        default_num_spec_tokens=0,
        page_block_tokens=16,
        attention_geometry=AttentionGeometrySpec(
            attention_kind="hybrid_gdn_gqa",
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            has_compressed_kv_latent=False,
        ),
        primitive_ids=(
            "norm.rmsnorm_gemma_unit_offset",
            "rope.neox_half_rotary_fp32",
        ),
    )
)

register_model_family(
    ModelFamilySpec(
        name="qwen4_moe",
        architecture="Qwen4-35B-A3B MoE (GatedDeltaNet + QSA + 4-Stream HC + PLE + MoE + MTP)",
        operator_families=(
            "moe_experts",
            "gdn_recurrent",
            "qsa_sparse_attn",
            "hyper_connections",
            "ple_ngram_embedding",
            "attn_qkv_o_proj",
            "allreduce",
            "lm_head",
        ),
        default_speculative_method="mtp",
        default_num_spec_tokens=3,
        page_block_tokens=16,
        parity_prompt_ids=(248045, 8678, 198, 24342, 286),
        attention_geometry=AttentionGeometrySpec(
            attention_kind="hybrid_gdn_gqa",
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            has_compressed_kv_latent=False,
        ),
        primitive_ids=(
            "norm.rmsnorm_gemma_unit_offset",
            "rope.neox_half_rotary_fp32",
            "hc4.widen_streams_4x",
            "hc4.qwen_lowrank_gated",
        ),
    )
)

register_model_family(
    ModelFamilySpec(
        name="qwen38_flash_next",
        architecture="Qwen3.8-Flash-Next (48L GDN+QSA + H=2560 4-Stream HC + PLE + 512E Top-10 MoE + MTP-3)",
        operator_families=(
            "moe_experts",
            "gdn_recurrent",
            "qsa_sparse_attn",
            "hyper_connections",
            "ple_ngram_embedding",
            "attn_qkv_o_proj",
            "allreduce",
            "lm_head",
        ),
        default_speculative_method="mtp",
        default_num_spec_tokens=3,
        page_block_tokens=16,
        parity_prompt_ids=(248045, 8678, 198, 24342, 286),
        attention_geometry=AttentionGeometrySpec(
            attention_kind="hybrid_gdn_gqa",
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            has_compressed_kv_latent=False,
        ),
        primitive_ids=(
            "norm.rmsnorm_gemma_unit_offset",
            "rope.neox_half_rotary_fp32",
            "hc4.widen_streams_4x",
            "hc4.qwen_lowrank_gated",
        ),
    )
)

register_model_family(
    ModelFamilySpec(
        name="hy_v4_flash",
        architecture="Tencent-Hunyuan Hy4-flash (iHC 4-Stream + Absorbed Sink MLA/SWA + Clamped Latent MoE + Engram + DFly2)",
        operator_families=(
            "moe_experts",
            "sparse_attn",
            "ihc_mixes",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "allreduce",
            "lm_head",
        ),
        default_speculative_method="dfly2",
        default_num_spec_tokens=5,
        page_block_tokens=128,
        attention_geometry=AttentionGeometrySpec(
            attention_kind="mla_sparse_swa",
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            has_compressed_kv_latent=True,
        ),
        primitive_ids=(
            "gemm.fp8_e4m3_block128.bf16_out",
            "gemm.grouped_moe_fp8_e4m3_block128.bf16_out",
            "norm.rmsnorm_t5_bf16_mul",
            "rope.interleaved_fp32_pairs",
            "attn.mla_absorbed_gated_sink",
            "hc4.widen_streams_4x",
            "hc4.ihc_sigmoid",
        ),
    )
)

register_model_family(
    ModelFamilySpec(
        name="hy4_flash",
        architecture=(
            "Tencent-Hunyuan/Hy4-flash (Hybrid Gated-MLA 12-Indexed/30-SWA + "
            "LatentMoE + 4-Stream iHC + Engram + DFly2)"
        ),
        operator_families=(
            "latent_moe_experts",
            "sparse_attn",
            "swa_mla_attn",
            "ihc_mixes",
            "engram_ngram_memory",
            "compressed_indexer",
            "allreduce",
            "lm_head",
        ),
        default_speculative_method="dfly2",
        default_num_spec_tokens=5,
        page_block_tokens=128,
        parity_prompt_ids=(120000, 9906, 11, 358, 1097),
        attention_geometry=AttentionGeometrySpec(
            attention_kind="mla_sparse_swa",
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            v_head_dim=256,
            has_compressed_kv_latent=True,
        ),
        primitive_ids=(
            "gemm.fp8_e4m3_block128.bf16_out",
            "gemm.grouped_moe_fp8_e4m3_block128.bf16_out",
            "norm.rmsnorm_t5_bf16_mul",
            "rope.interleaved_fp32_pairs",
            "attn.mla_absorbed_gated_sink",
            "hc4.widen_streams_4x",
            "hc4.ihc_sigmoid",
        ),
    )
)


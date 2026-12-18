"""Two-Key Shared Operator Primitive Registry (`PrimitiveAlgebraId` x `LayoutSpecializationId`).

Separates immutable Ring-0 mathematical operator semantics from evolvable Ring-1/2
hardware tile/bucket specializations across model families (`DeepSeek-V4.1`, `Qwen3.5`,
`Qwen4`, `Hy4-flash`):

1. **`PrimitiveAlgebraSpec` (Ring-0)**:
   - Keyed by `primitive_id` (e.g. `gemm.fp8_e4m3_block128.bf16_out`,
     `norm.rmsnorm_gemma_unit_offset` vs `norm.rmsnorm_t5_bf16_mul`).
   - Bound 1:1 to a symbolic-dimension `TensorLeanFiveTupleSpec` with frozen
     `ring0_math_sha256` and an `AdversarialOpFamily` stress suite.
   - Distinct mathematical algebras (such as Gemma `(1 + w)` vs T5 `bf16(norm) * w`,
     or `mHC` Sinkhorn vs `Qwen4` low-rank HC vs `Hy4` Sinkhorn-free `iHC`) remain
     strictly separate Ring-0 primitives so greedy token parity and `ring0_math_sha256`
     are never compromised by boolean mega-kernel flags.
2. **`LayoutSpecializationSpec` (Ring-1/2)**:
   - Keyed by `specialization_id`, referencing a parent `primitive_id` plus `gpu_arch`,
     `KernelDslTemplate`, shape-bucket ladder, and `xengine` Python entrypoint.
3. **Soft-Decoupled `xengine` AST Handshake (`verify_xengine_primitive_handshake`)**:
   - Inspects `<xengine_root>/worker/xengine_worker/kernels_<arch>/primitives/manifest.py`
     via pure Python `ast` (zero GPU import required) to report capability gaps and
     fail-stop on any `ring0_math_sha256` drift (`[Evolith-Prim-02]`).
"""

from __future__ import annotations

import ast
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from evolith.core.adversarial_parity import AdversarialOpFamily
from evolith.core.dsl_templates import BUILTIN_KERNEL_DSL_TEMPLATES, KernelDslTemplate
from evolith.core.knowledge import _canonical_arch_family
from evolith.formal.tensorlean import TensorLeanFiveTupleSpec, TensorLeanToleranceSpec
from evolith.model_families import get_model_family


class PrimitiveAlgebraSpec(BaseModel):
    """Immutable Ring-0 mathematical primitive specification shared across model families."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primitive_id: str
    operator_family: str
    adversarial_family: AdversarialOpFamily
    tensorlean_spec: TensorLeanFiveTupleSpec
    compatible_models: tuple[str, ...] = ()
    shareable_kernel: bool = True
    description: str

    @property
    def ring0_math_sha256(self) -> str:
        return self.tensorlean_spec.compute_ring0_math_sha256()


class LayoutSpecializationSpec(BaseModel):
    """Evolvable Ring-1/2 hardware layout/tile specialization for a `PrimitiveAlgebraSpec`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    specialization_id: str
    primitive_id: str
    gpu_arch: str
    dsl_template: KernelDslTemplate
    shape_bucket_ladder: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
    xengine_entrypoint: str

    @model_validator(mode="after")
    def _validate_template_link(self) -> LayoutSpecializationSpec:
        if (
            self.dsl_template.primitive_id is not None
            and self.dsl_template.primitive_id != self.primitive_id
        ):
            raise ValueError(
                f"[Evolith-Prim-01] Specialization `{self.specialization_id}` binds primitive "
                f"`{self.primitive_id}` != template primitive `{self.dsl_template.primitive_id}`"
            )
        return self


class PrimitiveHandshakeReport(BaseModel):
    """Result of AST handshake between Evolith's Ring-0 registry and a `xengine` checkout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    gpu_arch: str
    manifest_relpath: str
    verified_primitives: tuple[str, ...] = ()
    missing_primitives: tuple[str, ...] = ()
    hash_mismatches: tuple[str, ...] = ()


BUILTIN_PRIMITIVE_ALGEBRAS: dict[str, PrimitiveAlgebraSpec] = {
    "gemm.fp8_e4m3_block128.bf16_out": PrimitiveAlgebraSpec(
        primitive_id="gemm.fp8_e4m3_block128.bf16_out",
        operator_family="attn_qkv_o_proj",
        adversarial_family=AdversarialOpFamily.MOE_GROUPED_GEMM,
        compatible_models=("deepseek_v41", "qwen35_moe", "hy_v4_flash", "hy4_flash"),
        description="Dense FP8 E4M3 GEMM with [1,128] per-token activation scales and [128,128] weight block scales accumulating in FP32 to BF16.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="gemm_fp8_e4m3_block128_bf16_out",
            namespace="Evolith.Primitives",
            symbolic_dims=("M", "N", "K"),
            in_type_decl="Fp8Block128GemmIn ℝ M N K",
            out_type_decl="Tensor ℝ [M, N]",
            requires_lean="fun _ inp => M ≥ 0 ∧ N > 0 ∧ K > 0 ∧ K % 128 = 0 ∧ K ≤ 16384",
            spec_math_lean=(
                "fun _ inp => bf16_round (∑ kb : Fin (K / 128), "
                "(inp.a_scale[:, kb] * inp.b_scale[N / 128, kb]) • (inp.a_q[:, kb] @ inp.b_q[:, kb]ᵀ))"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="fp8_e4m3",
                accumulate_dtype="fp32",
                output_dtype="bf16",
                quantization_origin="native_checkpoint",
                reduction_depth=16384,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "gemm.grouped_moe_fp8_e4m3_block128.bf16_out": PrimitiveAlgebraSpec(
        primitive_id="gemm.grouped_moe_fp8_e4m3_block128.bf16_out",
        operator_family="moe_experts",
        adversarial_family=AdversarialOpFamily.MOE_GROUPED_GEMM,
        compatible_models=("deepseek_v41", "qwen35_moe", "hy_v4_flash", "hy4_flash"),
        description="Ragged/grouped MoE expert FP8 E4M3 Block-128 GEMM/GEMV with optional routing weight scale and FP32 accumulation to BF16.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="gemm_grouped_moe_fp8_e4m3_block128_bf16_out",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "E", "N", "K"),
            in_type_decl="GroupedFp8Block128MoeIn ℝ T E N K",
            out_type_decl="Tensor ℝ [T, N]",
            requires_lean="fun _ inp => T ≥ 0 ∧ E > 0 ∧ K % 128 = 0 ∧ K ≤ 16384",
            spec_math_lean=(
                "fun _ inp => bf16_round (∑ e : ActiveExperts inp, "
                "inp.route_w[e] • block128_fp8_gemm inp.x inp.w[e] inp.w_scale[e])"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="fp8_e4m3",
                accumulate_dtype="fp32",
                output_dtype="bf16",
                quantization_origin="native_checkpoint",
                reduction_depth=16384,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "norm.rmsnorm_gemma_unit_offset": PrimitiveAlgebraSpec(
        primitive_id="norm.rmsnorm_gemma_unit_offset",
        operator_family="epilogue_norm_quant",
        adversarial_family=AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM,
        compatible_models=("qwen35_dense", "qwen35_moe", "qwen4_moe", "qwen38_flash_next"),
        description="Zero-centered Gemma/Qwen RMSNorm computing `(x_f32 * rsqrt(mean(x^2) + eps)) * (1.0 + w_f32)` in FP32 before BF16 cast (supports grouped & ungrouped rows).",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="norm_rmsnorm_gemma_unit_offset",
            namespace="Evolith.Primitives",
            symbolic_dims=("M", "G", "D"),
            in_type_decl="GemmaRmsNormIn ℝ M G D",
            out_type_decl="Tensor ℝ [M, G, D]",
            requires_lean="fun _ inp => M ≥ 0 ∧ G ≥ 1 ∧ D > 0 ∧ D ≤ 16384 ∧ inp.eps > 0",
            spec_math_lean=(
                "fun _ inp => bf16_round ((inp.x * rsqrt (mean_sq inp.x + inp.eps)) * (1.0 + inp.w))"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=16384,
                max_rel_err=2.0**-7,
                max_abs_err=1e-3,
            ),
        ),
    ),
    "norm.rmsnorm_t5_bf16_mul": PrimitiveAlgebraSpec(
        primitive_id="norm.rmsnorm_t5_bf16_mul",
        operator_family="epilogue_norm_quant",
        adversarial_family=AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM,
        compatible_models=("hy_v4_flash", "hy4_flash"),
        description="T5/Hunyuan RMSNorm casting normalized activation `(x_f32 * rsqrt(mean(x^2) + eps)).to(bf16)` to BF16 prior to multiplying by `w_bf16`.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="norm_rmsnorm_t5_bf16_mul",
            namespace="Evolith.Primitives",
            symbolic_dims=("M", "D"),
            in_type_decl="T5RmsNormIn ℝ M D",
            out_type_decl="Tensor ℝ [M, D]",
            requires_lean="fun _ inp => M ≥ 0 ∧ D > 0 ∧ D ≤ 16384 ∧ inp.eps > 0",
            spec_math_lean=(
                "fun _ inp => bf16_mul (bf16_round (inp.x * rsqrt (mean_sq inp.x + inp.eps))) inp.w_bf16"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=16384,
                max_rel_err=2.0**-7,
                max_abs_err=1e-3,
            ),
        ),
    ),
    "norm.rmsnorm_mxfp8_group32": PrimitiveAlgebraSpec(
        primitive_id="norm.rmsnorm_mxfp8_group32",
        operator_family="epilogue_norm_quant",
        adversarial_family=AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM,
        compatible_models=("deepseek_v41",),
        description="Fused FP32 RMSNorm + MXFP8 (group-32 E4M3 values + E8M0 power-of-two exponent scale).",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="norm_rmsnorm_mxfp8_group32",
            namespace="Evolith.Primitives",
            symbolic_dims=("M", "H"),
            in_type_decl="MxFp8NormIn ℝ M H",
            out_type_decl="MxFp8NormOut M H",
            requires_lean="fun _ inp => M ≥ 0 ∧ H > 0 ∧ H % 32 = 0 ∧ H ≤ 16384 ∧ inp.eps > 0",
            spec_math_lean=(
                "fun _ inp => mxfp8_group32_quantize ((inp.x * rsqrt (mean_sq inp.x + inp.eps)) * inp.w)"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="fp8_e4m3",
                accumulate_dtype="fp32",
                output_dtype="bf16",
                quantization_origin="native_checkpoint",
                reduction_depth=16384,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "rope.interleaved_fp32_pairs": PrimitiveAlgebraSpec(
        primitive_id="rope.interleaved_fp32_pairs",
        operator_family="sparse_attn",
        adversarial_family=AdversarialOpFamily.PAGED_KV_APPEND_ROPE,
        compatible_models=("deepseek_v41", "hy_v4_flash", "hy4_flash"),
        description="GLM/DeepSeek/Hy4 interleaved `(2*d, 2*d+1)` FP32 rotary embedding cast back to BF16.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="rope_interleaved_fp32_pairs",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "H", "D_rot"),
            in_type_decl="InterleavedRopeIn ℝ T H D_rot",
            out_type_decl="Tensor ℝ [T, H, D_rot]",
            requires_lean="fun _ inp => T ≥ 0 ∧ H ≥ 1 ∧ D_rot > 0 ∧ D_rot % 2 = 0 ∧ D_rot ≤ 256",
            spec_math_lean=(
                "fun _ inp => bf16_round (interleaved_rotary_fp32 inp.x inp.cos inp.sin)"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=16,
                max_rel_err=2.0**-7,
                max_abs_err=1e-3,
            ),
        ),
    ),
    "rope.neox_half_rotary_fp32": PrimitiveAlgebraSpec(
        primitive_id="rope.neox_half_rotary_fp32",
        operator_family="attn_qkv_o_proj",
        adversarial_family=AdversarialOpFamily.PAGED_KV_APPEND_ROPE,
        compatible_models=("qwen35_dense", "qwen35_moe", "qwen4_moe", "qwen38_flash_next"),
        description="NeoX split-half `(x[:D/2], x[D/2:])` partial/full FP32 rotary embedding.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="rope_neox_half_rotary_fp32",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "H", "D_head", "D_rot"),
            in_type_decl="NeoxRopeIn ℝ T H D_head D_rot",
            out_type_decl="Tensor ℝ [T, H, D_head]",
            requires_lean="fun _ inp => T ≥ 0 ∧ H ≥ 1 ∧ D_rot % 2 = 0 ∧ D_rot ≤ D_head ∧ D_head ≤ 512",
            spec_math_lean=(
                "fun _ inp => bf16_round (neox_partial_rotary_fp32 inp.x inp.cos inp.sin)"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=16,
                max_rel_err=2.0**-7,
                max_abs_err=1e-3,
            ),
        ),
    ),
    "attn.mla_absorbed_latent": PrimitiveAlgebraSpec(
        primitive_id="attn.mla_absorbed_latent",
        operator_family="sparse_attn",
        adversarial_family=AdversarialOpFamily.MLA_OR_VARLEN_ATTN,
        compatible_models=("deepseek_v41",),
        description="Symbolic absorbed Multi-head Latent Attention `(q_nope @ k_lat^T + q_rot @ k_rot^T) * sm_scale` over paged `[k_lat, k_rot]` KV cache.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="attn_mla_absorbed_latent",
            namespace="Evolith.Primitives",
            symbolic_dims=("B", "S", "H", "KV_LORA", "D_ROPE"),
            in_type_decl="AbsorbedMlaIn ℝ B S H KV_LORA D_ROPE",
            out_type_decl="Tensor ℝ [B, H, KV_LORA]",
            requires_lean="fun _ inp => B ≥ 0 ∧ S ≥ 0 ∧ H ≥ 1 ∧ KV_LORA ≤ 1024 ∧ D_ROPE ≤ 128",
            spec_math_lean=(
                "fun _ inp => bf16_round (online_softmax_attn ((inp.q_nope @ inp.k_latᵀ + inp.q_rot @ inp.k_rotᵀ) * inp.sm_scale) inp.k_lat)"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=4096,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "attn.mla_absorbed_gated_sink": PrimitiveAlgebraSpec(
        primitive_id="attn.mla_absorbed_gated_sink",
        operator_family="sparse_attn",
        adversarial_family=AdversarialOpFamily.MLA_OR_VARLEN_ATTN,
        compatible_models=("hy_v4_flash", "hy4_flash"),
        description="Symbolic absorbed MLA with learnable per-head attention sink denominator `exp(sink_h - m)` and post-attention sigmoid gate.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="attn_mla_absorbed_gated_sink",
            namespace="Evolith.Primitives",
            symbolic_dims=("B", "S", "H", "KV_LORA", "D_ROPE"),
            in_type_decl="AbsorbedSinkMlaIn ℝ B S H KV_LORA D_ROPE",
            out_type_decl="Tensor ℝ [B, H, KV_LORA]",
            requires_lean="fun _ inp => B ≥ 0 ∧ S ≥ 0 ∧ H ≥ 1 ∧ KV_LORA ≤ 1024 ∧ D_ROPE ≤ 128",
            spec_math_lean=(
                "fun _ inp => bf16_round (sigmoid inp.gate * sink_online_softmax_attn inp.q_nope inp.q_rot inp.k_lat inp.k_rot inp.sinks inp.sm_scale)"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=4096,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "hc4.widen_streams_4x": PrimitiveAlgebraSpec(
        primitive_id="hc4.widen_streams_4x",
        operator_family="hyper_connections",
        adversarial_family=AdversarialOpFamily.PAGED_KV_APPEND_ROPE,
        compatible_models=("deepseek_v41", "qwen4_moe", "qwen38_flash_next", "hy_v4_flash", "hy4_flash"),
        description="Shared lossless 4-stream residual widening replicating `[T, H] -> [T, 4, H]`.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="hc4_widen_streams_4x",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "H"),
            in_type_decl="Tensor ℝ [T, H]",
            out_type_decl="Tensor ℝ [T, 4, H]",
            requires_lean="fun _ x => T ≥ 0 ∧ H > 0",
            spec_math_lean="fun _ x => broadcast_stream_4x x",
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=1,
                max_rel_err=0.0,
                max_abs_err=0.0,
            ),
        ),
    ),
    # --- 3 Explicitly Distinct 4-Stream HC Algebras (`shareable_kernel=False` across models) ---
    "hc4.mhc_sinkhorn": PrimitiveAlgebraSpec(
        primitive_id="hc4.mhc_sinkhorn",
        operator_family="mhc_mixes",
        adversarial_family=AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM,
        compatible_models=("deepseek_v41",),
        shareable_kernel=False,
        description="DeepSeek-V4.1 Manifold-Constrained Hyper-Connections (`mHC`) with Sinkhorn-Knopp doubly-stochastic 4x4 projection.",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="hc4_mhc_sinkhorn",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "H"),
            in_type_decl="Tensor ℝ [T, 4, H]",
            out_type_decl="Tensor ℝ [T, H]",
            requires_lean="fun _ x => T ≥ 0 ∧ H > 0 ∧ H ≤ 16384",
            spec_math_lean="fun _ x => mhc_sinkhorn_collapse x",
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=8192,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "hc4.qwen_lowrank_gated": PrimitiveAlgebraSpec(
        primitive_id="hc4.qwen_lowrank_gated",
        operator_family="hyper_connections",
        adversarial_family=AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM,
        compatible_models=("qwen4_moe", "qwen38_flash_next"),
        shareable_kernel=False,
        description="Qwen4 low-rank gated 4-stream Hyper-Connections (`260 -> 256` BF16 `0.25*d` SiLU bottleneck + grouped GemmaRMSNorm).",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="hc4_qwen_lowrank_gated",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "H"),
            in_type_decl="Tensor ℝ [T, 4, H]",
            out_type_decl="Tensor ℝ [T, H]",
            requires_lean="fun _ x => T ≥ 0 ∧ H > 0 ∧ H ≤ 16384",
            spec_math_lean="fun _ x => qwen4_lowrank_gated_hc x",
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=8192,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
    "hc4.ihc_sigmoid": PrimitiveAlgebraSpec(
        primitive_id="hc4.ihc_sigmoid",
        operator_family="ihc_mixes",
        adversarial_family=AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM,
        compatible_models=("hy_v4_flash", "hy4_flash"),
        shareable_kernel=False,
        description="Hy4-flash Sinkhorn-free `iHC` (`unweighted_rmsnorm(flat_4H) -> sigmoid(m*scale + b) + 1e-6 -> T5 RMSNorm`).",
        tensorlean_spec=TensorLeanFiveTupleSpec(
            spec_id="hc4_ihc_sigmoid",
            namespace="Evolith.Primitives",
            symbolic_dims=("T", "H"),
            in_type_decl="Tensor ℝ [T, 4, H]",
            out_type_decl="Tensor ℝ [T, H]",
            requires_lean="fun _ x => T ≥ 0 ∧ H > 0 ∧ H ≤ 16384",
            spec_math_lean=(
                "fun _ x => t5_rmsnorm (∑ s : Fin 4, (sigmoid (ihc_logit x s) + 1e-6) • x[:, s, :]) 1e-5"
            ),
            spec_tol=TensorLeanToleranceSpec(
                dtype="bf16",
                accumulate_dtype="fp32",
                reduction_depth=8192,
                max_rel_err=2.0**-7,
                max_abs_err=2e-3,
            ),
        ),
    ),
}


BUILTIN_LAYOUT_SPECIALIZATIONS: dict[str, LayoutSpecializationSpec] = {
    "sm120.triton.fp8_block128_gemm": LayoutSpecializationSpec(
        specialization_id="sm120.triton.fp8_block128_gemm",
        primitive_id="gemm.fp8_e4m3_block128.bf16_out",
        gpu_arch="sm120",
        dsl_template=BUILTIN_KERNEL_DSL_TEMPLATES["sm120_fp8_block128_gemm_triton"],
        xengine_entrypoint="xengine_worker.kernels_sm120.primitives.fp8_block128_gemm:fp8_block128_linear",
    ),
    "sm120.triton.rmsnorm_gemma": LayoutSpecializationSpec(
        specialization_id="sm120.triton.rmsnorm_gemma",
        primitive_id="norm.rmsnorm_gemma_unit_offset",
        gpu_arch="sm120",
        dsl_template=BUILTIN_KERNEL_DSL_TEMPLATES["sm120_rmsnorm_gemma_triton"],
        xengine_entrypoint="xengine_worker.kernels_sm120.primitives.rmsnorm:rmsnorm_gemma_unit_offset",
    ),
    "sm120.triton.rmsnorm_t5": LayoutSpecializationSpec(
        specialization_id="sm120.triton.rmsnorm_t5",
        primitive_id="norm.rmsnorm_t5_bf16_mul",
        gpu_arch="sm120",
        dsl_template=BUILTIN_KERNEL_DSL_TEMPLATES["sm120_rmsnorm_t5_triton"],
        xengine_entrypoint="xengine_worker.kernels_sm120.primitives.rmsnorm:rmsnorm_t5_bf16_mul",
    ),
    "sm120.triton.mla_absorbed_decode": LayoutSpecializationSpec(
        specialization_id="sm120.triton.mla_absorbed_decode",
        primitive_id="attn.mla_absorbed_latent",
        gpu_arch="sm120",
        dsl_template=BUILTIN_KERNEL_DSL_TEMPLATES["sm120_mla_absorbed_decode_triton"],
        xengine_entrypoint="xengine_worker.kernels_sm120.primitives.mla_absorbed:paged_mla_absorbed_decode",
    ),
}


def get_primitive_algebra(primitive_id: str) -> PrimitiveAlgebraSpec:
    if primitive_id not in BUILTIN_PRIMITIVE_ALGEBRAS:
        raise KeyError(
            f"[Evolith-Prim-01] Unknown `PrimitiveAlgebraId` `{primitive_id}`; "
            f"available: {sorted(BUILTIN_PRIMITIVE_ALGEBRAS)}"
        )
    return BUILTIN_PRIMITIVE_ALGEBRAS[primitive_id]


def list_specializations_for_primitive(
    primitive_id: str,
    *,
    gpu_arch: str | None = None,
) -> tuple[LayoutSpecializationSpec, ...]:
    get_primitive_algebra(primitive_id)
    out: list[LayoutSpecializationSpec] = []
    for spec in BUILTIN_LAYOUT_SPECIALIZATIONS.values():
        if spec.primitive_id != primitive_id:
            continue
        if gpu_arch and _canonical_arch_family(spec.gpu_arch) != _canonical_arch_family(gpu_arch):
            continue
        out.append(spec)
    return tuple(sorted(out, key=lambda item: item.specialization_id))


def inspect_xengine_registered_primitives(
    xengine_root: Path,
    *,
    gpu_arch: str = "sm120",
) -> tuple[str, dict[str, dict[str, str]]]:
    """Parse `REGISTERED_PRIMITIVES` from `<xengine_root>` via pure Python AST (zero GPU execution)."""
    canon = _canonical_arch_family(gpu_arch)
    manifest_rel = f"worker/xengine_worker/kernels_{canon}/primitives/manifest.py"
    manifest_path = xengine_root / manifest_rel
    if not manifest_path.is_file():
        return manifest_rel, {}
    tree = ast.parse(manifest_path.read_text(encoding="utf-8"), filename=manifest_rel)
    for node in tree.body:
        target_name = ""
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        if target_name == "REGISTERED_PRIMITIVES" and val_node is not None:
            parsed = ast.literal_eval(val_node)
            if isinstance(parsed, dict):
                return manifest_rel, {
                    str(k): {str(sk): str(sv) for sk, sv in v.items()}
                    for k, v in parsed.items()
                    if isinstance(v, dict)
                }
    return manifest_rel, {}


def verify_xengine_primitive_handshake(
    xengine_root: Path,
    *,
    gpu_arch: str = "sm120",
    model_family: str | None = None,
    required_primitives: tuple[str, ...] | None = None,
) -> PrimitiveHandshakeReport:
    """Verify soft-decoupled `PrimitiveAlgebraId` & `ring0_math_sha256` handshake against a `xengine` checkout."""
    manifest_rel, xengine_map = inspect_xengine_registered_primitives(xengine_root, gpu_arch=gpu_arch)
    if required_primitives is not None:
        req_ids = required_primitives
    elif model_family is not None:
        req_ids = get_model_family(model_family).primitive_ids
    else:
        req_ids = tuple(
            pid for pid, spec in sorted(BUILTIN_PRIMITIVE_ALGEBRAS.items()) if spec.shareable_kernel
        )

    verified: list[str] = []
    missing: list[str] = []
    mismatches: list[str] = []
    for pid in req_ids:
        alg = get_primitive_algebra(pid)
        if pid not in xengine_map:
            missing.append(pid)
            continue
        entry = xengine_map[pid]
        declared_sha = entry.get("ring0_math_sha256", "").strip()
        expected_sha = alg.ring0_math_sha256
        if declared_sha and declared_sha != expected_sha:
            mismatches.append(
                f"[Evolith-Prim-02] `{pid}` Ring-0 math hash mismatch between Evolith (`{expected_sha[:12]}`) "
                f"and `{manifest_rel}` (`{declared_sha[:12]}`) | mathematical contract drifted across repos | "
                "Fix: align the operator math or introduce a distinct `PrimitiveAlgebraId`."
            )
        else:
            verified.append(pid)

    return PrimitiveHandshakeReport(
        passed=(not missing and not mismatches),
        gpu_arch=_canonical_arch_family(gpu_arch),
        manifest_relpath=manifest_rel,
        verified_primitives=tuple(verified),
        missing_primitives=tuple(missing),
        hash_mismatches=tuple(mismatches),
    )

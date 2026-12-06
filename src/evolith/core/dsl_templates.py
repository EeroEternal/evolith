"""Register-Contract-Enforced Kernel DSL Evolution Templates (`P2-2`).

Provides declarative kernel templates across `Triton`, `CuTe-DSL`, and `TileLang`
paired with mandatory `ptxas` register-ceiling, zero-spill, and zero-runtime-autotune
contracts so kernel evolution stays inside hardware register-wall limits.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from evolith.core.register_wall import evaluate_register_spill_gate, parse_ptxas_verbose_log


class KernelDslBackend(StrEnum):
    TRITON = "triton"
    CUTE_DSL = "cute_dsl"
    TILELANG = "tilelang"


class KernelDslTemplate(BaseModel):
    model_config = ConfigDict(frozen=True)

    template_id: str
    backend: KernelDslBackend
    arch_tag: str
    target_op_family: str
    primitive_id: str | None = None
    max_registers_per_thread: int = Field(default=240, ge=32, le=256)
    max_spill_bytes: int = Field(default=0, ge=0)
    max_shared_mem_bytes: int = Field(default=98304, ge=0)
    required_static_tokens: tuple[str, ...] = ()
    forbidden_tokens: tuple[str, ...] = ("@triton.autotune",)
    ptxas_compile_flags: tuple[str, ...] = ("-v",)
    skeleton_code: str


BUILTIN_KERNEL_DSL_TEMPLATES: dict[str, KernelDslTemplate] = {
    "sm120_decode_epilogue_triton": KernelDslTemplate(
        template_id="sm120_decode_epilogue_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="epilogue_norm_quant",
        max_registers_per_thread=128,
        max_spill_bytes=0,
        max_shared_mem_bytes=65536,
        required_static_tokens=("@triton.jit", "tl.constexpr"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import triton\n"
            "import triton.language as tl\n\n"
            "@triton.jit\n"
            "def fused_residual_rmsnorm_kernel(\n"
            "    x_ptr, res_ptr, w_ptr, out_ptr,\n"
            "    M, N: tl.constexpr, EPS: tl.constexpr, BLOCK_N: tl.constexpr,\n"
            "):\n"
            "    row = tl.program_id(0)\n"
            "    cols = tl.arange(0, BLOCK_N)\n"
            "    mask = cols < N\n"
            "    acc = (tl.load(x_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "           + tl.load(res_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32))\n"
            "    var = tl.sum(acc * acc, axis=0) / N\n"
            "    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "    tl.store(out_ptr + row * N + cols, acc * tl.rsqrt(var + EPS) * w, mask=mask)\n"
        ),
    ),
    "sm120_fp8_mla_tile_cute_dsl": KernelDslTemplate(
        template_id="sm120_fp8_mla_tile_cute_dsl",
        backend=KernelDslBackend.CUTE_DSL,
        arch_tag="sm_120a",
        target_op_family="sparse_attn",
        max_registers_per_thread=240,
        max_spill_bytes=0,
        max_shared_mem_bytes=98304,
        required_static_tokens=("cutlass.cute", "@cute.jit"),
        forbidden_tokens=("@triton.autotune",),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a", "--maxrregcount=240"),
        skeleton_code=(
            "import cutlass.cute as cute\n\n"
            "@cute.jit\n"
            "def sm120_fp8_mla_subtile_kernel(q_tile, kv_nope_tile, kv_rope_tile, out_tile):\n"
            "    # Recycle score register slots across KV subtiles to stay <= 240 regs/thread\n"
            "    cute.gemm(q_tile, kv_nope_tile, out_tile, zero_init=True)\n"
        ),
    ),
    "sm120_grouped_moe_tilelang": KernelDslTemplate(
        template_id="sm120_grouped_moe_tilelang",
        backend=KernelDslBackend.TILELANG,
        arch_tag="sm_120a",
        target_op_family="moe_experts",
        max_registers_per_thread=224,
        max_spill_bytes=0,
        max_shared_mem_bytes=98304,
        required_static_tokens=("import tilelang", "T.Kernel"),
        forbidden_tokens=("@triton.autotune",),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import tilelang\n"
            "import tilelang.language as T\n\n"
            "def build_grouped_moe_tile(BLOCK_M: int = 64, BLOCK_N: int = 128, BLOCK_K: int = 64):\n"
            "    @T.prim_func\n"
            "    def main(A: T.Buffer((BLOCK_M, BLOCK_K), 'float16'), B: T.Buffer((BLOCK_K, BLOCK_N), 'float16'), C: T.Buffer((BLOCK_M, BLOCK_N), 'float32')):\n"
            "        with T.Kernel(1, threads=128):\n"
            "            T.gemm(A, B, C, clear_accum=True)\n"
            "    return main\n"
        ),
    ),
    "sm120_fp8_block128_gemm_triton": KernelDslTemplate(
        template_id="sm120_fp8_block128_gemm_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="attn_qkv_o_proj",
        primitive_id="gemm.fp8_e4m3_block128.bf16_out",
        max_registers_per_thread=224,
        max_spill_bytes=0,
        max_shared_mem_bytes=98304,
        required_static_tokens=("@triton.jit", "tl.dot", "tl.int64"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def fp8_block128_matmul_kernel(a_ptr, a_s_ptr, b_ptr, b_s_ptr, c_ptr, M, N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):\n"
            "    pid_m = tl.program_id(0).to(tl.int64)\n"
            "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
            "    # 128-element per-token activation x 128x128 weight block-scale FP8 GEMM\n"
            "    tl.dot(acc.to(tl.bfloat16), acc.to(tl.bfloat16))\n"
        ),
    ),
    "sm120_rmsnorm_gemma_triton": KernelDslTemplate(
        template_id="sm120_rmsnorm_gemma_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="epilogue_norm_quant",
        primitive_id="norm.rmsnorm_gemma_unit_offset",
        max_registers_per_thread=128,
        max_spill_bytes=0,
        max_shared_mem_bytes=65536,
        required_static_tokens=("@triton.jit", "1.0 +", "tl.int64"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def rmsnorm_gemma_unit_offset_kernel(x_ptr, w_ptr, out_ptr, stride, eps, N: tl.constexpr, BLOCK_N: tl.constexpr):\n"
            "    row = tl.program_id(0).to(tl.int64)\n"
            "    cols = tl.arange(0, BLOCK_N)\n"
            "    x = tl.load(x_ptr + row * stride + cols, mask=cols < N, other=0.0).to(tl.float32)\n"
            "    w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)\n"
            "    y = (x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)) * (1.0 + w)\n"
            "    tl.store(out_ptr + row * stride + cols, y.to(tl.bfloat16), mask=cols < N)\n"
        ),
    ),
    "sm120_rmsnorm_t5_triton": KernelDslTemplate(
        template_id="sm120_rmsnorm_t5_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="epilogue_norm_quant",
        primitive_id="norm.rmsnorm_t5_bf16_mul",
        max_registers_per_thread=128,
        max_spill_bytes=0,
        max_shared_mem_bytes=65536,
        required_static_tokens=("@triton.jit", "tl.bfloat16", "tl.int64"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def rmsnorm_t5_bf16_mul_kernel(x_ptr, w_ptr, out_ptr, stride, eps, N: tl.constexpr, BLOCK_N: tl.constexpr):\n"
            "    row = tl.program_id(0).to(tl.int64)\n"
            "    cols = tl.arange(0, BLOCK_N)\n"
            "    x = tl.load(x_ptr + row * stride + cols, mask=cols < N, other=0.0).to(tl.float32)\n"
            "    w = tl.load(w_ptr + cols, mask=cols < N, other=0.0).to(tl.bfloat16)\n"
            "    norm_bf16 = (x * tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)).to(tl.bfloat16)\n"
            "    tl.store(out_ptr + row * stride + cols, norm_bf16 * w, mask=cols < N)\n"
        ),
    ),
    "sm120_mla_absorbed_decode_triton": KernelDslTemplate(
        template_id="sm120_mla_absorbed_decode_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="sparse_attn",
        primitive_id="attn.mla_absorbed_latent",
        max_registers_per_thread=240,
        max_spill_bytes=0,
        max_shared_mem_bytes=98304,
        required_static_tokens=("@triton.jit", "tl.int64", "tl.exp"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a", "--maxrregcount=240"),
        skeleton_code=(
            "import triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def mla_absorbed_decode_kernel(q_nope_ptr, q_rot_ptr, kv_cache_ptr, out_ptr, sm_scale, KV_LORA: tl.constexpr, D_ROPE: tl.constexpr):\n"
            "    seq = tl.program_id(0).to(tl.int64)\n"
            "    m_i = -float('inf') + seq * 0.0\n"
            "    p = tl.exp(m_i - m_i)\n"
            "    tl.store(out_ptr + seq, p.to(tl.bfloat16))\n"
        ),
    ),
    "sm120_hy4_ihc_collapse_triton": KernelDslTemplate(
        template_id="sm120_hy4_ihc_collapse_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="ihc_mixes",
        max_registers_per_thread=128,
        max_spill_bytes=0,
        max_shared_mem_bytes=65536,
        required_static_tokens=("@triton.jit", "tl.int64", "tl.constexpr"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import triton\n"
            "import triton.language as tl\n\n"
            "@triton.jit\n"
            "def hy4_ihc_pre_collapse_rmsnorm_kernel(\n"
            "    streams_ptr, pre_ptr, norm_w_ptr, out_ptr,\n"
            "    T_valid, H: tl.constexpr, EPS: tl.constexpr, BLOCK_H: tl.constexpr,\n"
            "):\n"
            "    row = tl.program_id(0).to(tl.int64)\n"
            "    if row >= T_valid:\n"
            "        return\n"
            "    cols = tl.arange(0, BLOCK_H).to(tl.int64)\n"
            "    mask = cols < H\n"
            "    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)\n"
            "    for s in tl.static_range(4):\n"
            "        p = tl.load(pre_ptr + row * 4 + s).to(tl.float32)\n"
            "        v = tl.load(streams_ptr + (row * 4 + s) * H + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "        acc += p * v\n"
            "    var = tl.sum(acc * acc, axis=0) / H\n"
            "    w = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "    tl.store(out_ptr + row * H + cols, acc * tl.rsqrt(var + EPS) * w, mask=mask)\n"
        ),
    ),
    "sm120_hy4_clamped_swiglu_triton": KernelDslTemplate(
        template_id="sm120_hy4_clamped_swiglu_triton",
        backend=KernelDslBackend.TRITON,
        arch_tag="sm_120a",
        target_op_family="latent_moe_experts",
        max_registers_per_thread=128,
        max_spill_bytes=0,
        max_shared_mem_bytes=65536,
        required_static_tokens=("@triton.jit", "tl.int64", "tl.constexpr"),
        forbidden_tokens=("@triton.autotune", ".item()"),
        ptxas_compile_flags=("-v", "--gpu-name=sm_120a"),
        skeleton_code=(
            "import triton\n"
            "import triton.language as tl\n\n"
            "@triton.jit\n"
            "def hy4_clamped_swiglu_kernel(\n"
            "    gate_up_ptr, out_ptr, M_valid,\n"
            "    I_DIM: tl.constexpr, LIMIT: tl.constexpr, BLOCK_I: tl.constexpr,\n"
            "):\n"
            "    row = tl.program_id(0).to(tl.int64)\n"
            "    if row >= M_valid:\n"
            "        return\n"
            "    cols = tl.arange(0, BLOCK_I).to(tl.int64)\n"
            "    mask = cols < I_DIM\n"
            "    g = tl.load(gate_up_ptr + row * (2 * I_DIM) + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "    u = tl.load(gate_up_ptr + row * (2 * I_DIM) + I_DIM + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "    g = tl.minimum(g, LIMIT)\n"
            "    u = tl.minimum(tl.maximum(u, -LIMIT), LIMIT)\n"
            "    act = (g * tl.sigmoid(g)) * u\n"
            "    tl.store(out_ptr + row * I_DIM + cols, act, mask=mask)\n"
        ),
    ),
}


def validate_candidate_against_dsl_template(
    template: KernelDslTemplate,
    candidate_source: str,
    *,
    ptxas_log: str = "",
) -> tuple[bool, tuple[str, ...]]:
    """Enforce static DSL token invariants plus `ptxas` register/spill/smem ceilings."""
    reasons: list[str] = []
    for req in template.required_static_tokens:
        if req not in candidate_source:
            reasons.append(
                f"[Evolith-DSL-01] `{template.template_id}` candidate missing required `{req}` construct "
                "| breaks static compilation contract for this DSL backend "
                f"| Fix: retain `{req}` with compile-time static tile parameters."
            )
    for bad in template.forbidden_tokens:
        if bad in candidate_source:
            reasons.append(
                f"[Evolith-DSL-02] `{template.template_id}` candidate contains forbidden `{bad}` "
                "| introduces runtime JIT autotuning or host synchronization stalls "
                f"| Fix: remove `{bad}` and bind static bucket parameters at compile time."
            )
    if ptxas_log.strip():
        audits = parse_ptxas_verbose_log(ptxas_log)
        if not audits:
            reasons.append(
                f"[Evolith-DSL-03] `{template.template_id}` received non-empty ptxas_log with zero parsed kernel entries"
            )
        else:
            spill_ok, spill_reasons = evaluate_register_spill_gate(
                audits, max_spill_bytes=template.max_spill_bytes
            )
            if not spill_ok:
                reasons.extend(f"[Evolith-DSL-03] {r}" for r in spill_reasons)
            for aud in audits:
                if aud.regs_per_thread > template.max_registers_per_thread:
                    reasons.append(
                        f"[Evolith-DSL-03] Kernel `{aud.kernel_name}` uses {aud.regs_per_thread} regs/thread "
                        f"> template cap {template.max_registers_per_thread}"
                    )
                if aud.shared_mem_bytes > template.max_shared_mem_bytes:
                    reasons.append(
                        f"[Evolith-DSL-03] Kernel `{aud.kernel_name}` uses {aud.shared_mem_bytes} B smem "
                        f"> template cap {template.max_shared_mem_bytes} B"
                    )
    return (len(reasons) == 0), tuple(reasons)

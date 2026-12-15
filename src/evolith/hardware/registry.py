from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RegisterMicroarchSpec:
    """Microarchitectural register-file, Tensor/Matrix-Core, and roofline traits."""

    regs_per_sm: int = 65536
    max_regs_per_thread: int = 255
    warpgroup_setmaxnreg_cap: int | None = 240
    has_tensor_memory: bool = False
    mma_execution_model: str = "sync_warp_mma"
    spill_audit_tool: str = "ptxas"
    pipeline_priors: tuple[str, ...] = ()
    peak_hbm_bw_gb_s: float = 1792.0
    peak_dense_bf16_tflops: float = 503.8
    practical_bw_eff: float = 0.90
    practical_compute_eff: float = 0.60


@dataclass(frozen=True)
class AcceleratorSpec:
    """Immutable chip-family & microarchitectural specification supported by Evolith."""

    name: str
    vendor: str
    arch: str
    runtime: str
    interconnect: str
    default_world_size: int
    docker_backend: str
    cache_env_vars: tuple[str, ...] = (
        "TRITON_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
    )
    microarch: RegisterMicroarchSpec = RegisterMicroarchSpec()


_HARDWARE_REGISTRY: dict[str, AcceleratorSpec] = {}
_ARCH_ALIASES: dict[str, str] = {}


def register_accelerator(
    profile: AcceleratorSpec,
    *,
    aliases: tuple[str, ...] = (),
) -> AcceleratorSpec:
    _HARDWARE_REGISTRY[profile.name] = profile
    _ARCH_ALIASES[profile.name.lower()] = profile.name
    _ARCH_ALIASES[profile.arch.lower()] = profile.name
    _ARCH_ALIASES[profile.arch.lower().replace("_", "")] = profile.name
    for alias in aliases:
        _ARCH_ALIASES[alias.strip().lower()] = profile.name
    return profile


def get_accelerator(name: str) -> AcceleratorSpec:
    if name not in _HARDWARE_REGISTRY:
        available = sorted(_HARDWARE_REGISTRY)
        raise KeyError(f"Unknown hardware profile {name!r}; available: {available}")
    return _HARDWARE_REGISTRY[name]


def resolve_accelerator_by_arch(arch_or_name: str) -> AcceleratorSpec:
    """Resolve a canonical `AcceleratorSpec` from a profile name or compiler arch tag."""
    raw = arch_or_name.strip()
    if raw in _HARDWARE_REGISTRY:
        return _HARDWARE_REGISTRY[raw]
    norm = raw.lower()
    if norm in _ARCH_ALIASES:
        return _HARDWARE_REGISTRY[_ARCH_ALIASES[norm]]
    # Strip trailing feature suffixes such as `sm_120a` or `sm_100a`
    stripped = norm.rstrip("af")
    if stripped in _ARCH_ALIASES:
        return _HARDWARE_REGISTRY[_ARCH_ALIASES[stripped]]
    stripped_compact = stripped.replace("_", "")
    if stripped_compact in _ARCH_ALIASES:
        return _HARDWARE_REGISTRY[_ARCH_ALIASES[stripped_compact]]
    available = sorted(_HARDWARE_REGISTRY)
    raise KeyError(
        f"Unknown hardware profile or arch tag {arch_or_name!r}; available: {available}"
    )


def list_accelerators() -> list[AcceleratorSpec]:
    return [_HARDWARE_REGISTRY[k] for k in sorted(_HARDWARE_REGISTRY)]


register_accelerator(
    AcceleratorSpec(
        name="nvidia_sm120",
        vendor="nvidia",
        arch="sm_120",
        runtime="cuda-13.0+b12x+flashinfer",
        interconnect="pcie_p2p_shm",
        default_world_size=8,
        docker_backend="sm120",
        cache_env_vars=(
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "FLASHINFER_WORKSPACE_BASE",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=255,
            warpgroup_setmaxnreg_cap=240,
            has_tensor_memory=False,
            mma_execution_model="sync_warp_mma",
            spill_audit_tool="ptxas",
            pipeline_priors=(
                "within_gemm1_rz_zero_c",
                "subtile_score_slot_recycling",
                "mla_kv_rope_register_prefetch",
                "reverse_traversal_prologue_mask_peel",
                "algebraic_coord_over_identity_tensor",
                "compile_time_aux_output_elision",
            ),
            peak_hbm_bw_gb_s=1792.0,
            peak_dense_bf16_tflops=503.8,
        ),
    ),
    aliases=("sm120", "sm_120a", "sm120a", "cuda"),
)

register_accelerator(
    AcceleratorSpec(
        name="nvidia_sm100",
        vendor="nvidia",
        arch="sm_100",
        runtime="cuda-13.0+cutlass-tcgen05+flashinfer",
        interconnect="nvswitch",
        default_world_size=8,
        docker_backend="sm100",
        cache_env_vars=(
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "FLASHINFER_WORKSPACE_BASE",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=255,
            warpgroup_setmaxnreg_cap=240,
            has_tensor_memory=True,
            mma_execution_model="async_tcgen05_tmem",
            spill_audit_tool="ptxas",
            pipeline_priors=(
                "tmem_double_buffered_accumulators",
                "two_cta_cluster_mma",
                "compile_time_aux_output_elision",
            ),
            peak_hbm_bw_gb_s=8000.0,
            peak_dense_bf16_tflops=2250.0,
        ),
    ),
    aliases=("sm100", "sm_100a", "sm100a"),
)

register_accelerator(
    AcceleratorSpec(
        name="nvidia_sm90",
        vendor="nvidia",
        arch="sm_90",
        runtime="cuda-12.8+wgmma+flashinfer",
        interconnect="nvswitch",
        default_world_size=8,
        docker_backend="sm90",
        cache_env_vars=(
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
            "FLASHINFER_WORKSPACE_BASE",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=255,
            warpgroup_setmaxnreg_cap=240,
            has_tensor_memory=False,
            mma_execution_model="async_wgmma",
            spill_audit_tool="ptxas",
            pipeline_priors=(
                "pingpong_warpgroup_schedule",
                "wgmma_descriptor_pipelining",
                "compile_time_aux_output_elision",
            ),
            peak_hbm_bw_gb_s=3350.0,
            peak_dense_bf16_tflops=989.5,
        ),
    ),
    aliases=("sm90", "sm_90a", "sm90a"),
)

register_accelerator(
    AcceleratorSpec(
        name="thead_ppu_zw810e",
        vendor="thead",
        arch="ppu_zw810e",
        runtime="sail-1.7+hggc-12.3+triton-for-sail-3.4",
        interconnect="icnlink_p2p",
        default_world_size=8,
        docker_backend="sail",
        cache_env_vars=(
            "TRITON_CACHE_DIR",
            "TORCH_EXTENSIONS_DIR",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=255,
            warpgroup_setmaxnreg_cap=None,
            has_tensor_memory=False,
            mma_execution_model="sail_matrix_ozaki",
            spill_audit_tool="hggc",
            pipeline_priors=(
                "ozaki_bf16_split_mma",
                "warp_shfl_fp4_moe_gemv",
                "vec_1pass_mhc_fusion",
            ),
            peak_hbm_bw_gb_s=3200.0,
            peak_dense_bf16_tflops=512.0,
        ),
    ),
    aliases=("sail", "ppu001", "zw810e"),
)

register_accelerator(
    AcceleratorSpec(
        name="amd_rocm_gfx950",
        vendor="amd",
        arch="gfx950",
        runtime="rocm-7.1+aiter+hipgraph",
        interconnect="xgmi",
        default_world_size=8,
        docker_backend="rocm",
        cache_env_vars=(
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "MIOPEN_USER_DB_PATH",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=256,
            warpgroup_setmaxnreg_cap=None,
            has_tensor_memory=False,
            mma_execution_model="cdna_mfma_wave64",
            spill_audit_tool="rocprofv3",
            pipeline_priors=(
                "mfma_wave64_lds_swizzle",
                "hip_graph_max_autotune",
                "aiter_ck_fused_moe",
            ),
            peak_hbm_bw_gb_s=8000.0,
            peak_dense_bf16_tflops=2300.0,
        ),
    ),
    aliases=("rocm", "mi350x", "gfx942", "mi300x"),
)

register_accelerator(
    AcceleratorSpec(
        name="hygon_dcu_bw1000",
        vendor="hygon",
        arch="gfx936",
        runtime="dtk-26.10+hip+rccl+dushmem+tilelang",
        interconnect="hsw_all2all",
        default_world_size=8,
        docker_backend="dcu",
        cache_env_vars=(
            "TORCH_EXTENSIONS_DIR",
            "TRITON_CACHE_DIR",
            "TILELANG_CACHE_DIR",
            "MIOPEN_USER_DB_PATH",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=196608,
            max_regs_per_thread=256,
            warpgroup_setmaxnreg_cap=None,
            has_tensor_memory=False,
            mma_execution_model="hcu_mmac_wave64",
            spill_audit_tool="rocprofiler",
            pipeline_priors=(
                "wave64_uint4_skinny_gemv_m_le_8",
                "lds_1kb_fp8_e4m3fn_lut_dequant",
                "lds_mxfp4_e2m1_b32_lut_dequant",
                "hsw_piecewise_1shot_2shot_p2p_allreduce",
                "hip_graph_decode_bucket_capture",
                "bf16_matrix_core_prefill_301tflops",
            ),
            peak_hbm_bw_gb_s=1843.2,
            peak_dense_bf16_tflops=301.6,
            practical_bw_eff=0.63,
            practical_compute_eff=0.85,
        ),
    ),
    aliases=(
        "bw1000",
        "bw1000_h",
        "dcu",
        "hygon",
        "hygon_bw1000",
        "hygon_dcu",
        "gfx936",
        "c3000",
    ),
)

register_accelerator(
    AcceleratorSpec(
        name="apple_metal_m4",
        vendor="apple",
        arch="apple_m4",
        runtime="mlx+metal",
        interconnect="unified_memory",
        default_world_size=1,
        docker_backend="native_metal",
        cache_env_vars=(),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=32768,
            max_regs_per_thread=128,
            warpgroup_setmaxnreg_cap=None,
            has_tensor_memory=False,
            mma_execution_model="simdgroup_matrix_8x8",
            spill_audit_tool="metal_profiler",
            pipeline_priors=(
                "single_dispatch_residual_fusion",
                "threadgroup_32kb_tile_budget",
            ),
            peak_hbm_bw_gb_s=546.0,
            peak_dense_bf16_tflops=50.0,
        ),
    ),
    aliases=("metal", "mlx", "m4_max", "apple_silicon"),
)

@dataclass(frozen=True)
class Ascend910CVariantSpec:
    """Typed Ascend 910C (Atlas A3 / arch22) SoC sub-variant capabilities."""

    soc_name: str
    aic_cores: int
    aiv_cores: int
    ub_kib: int = 192
    l2_mib: int = 192
    aux_stream_aiv_cap: int = 32
    default_w8a8_attn: bool = True
    bmm_max_rows: int = 20
    supports_fp8_native: bool = False
    capabilities: tuple[str, ...] = (
        "MC2_FULLMESH_V2_COMM",
        "GMM1_SITU_QUANT_MSD",
        "ENGRAM_LOCAL_HOST_VMM",
        "ENGRAM_ROTATED_GATE",
        "NATIVE_INT8_SPARSE",
        "RMS_NORM_DYNAMIC_QUANT",
        "MM_REDUCE_SCATTER_BF16",
    )


ASCEND_910C_VARIANTS: dict[str, Ascend910CVariantSpec] = {
    "ascend910_9362": Ascend910CVariantSpec(
        soc_name="Ascend910_9362",
        aic_cores=20,
        aiv_cores=40,
        ub_kib=192,
        l2_mib=128,
        aux_stream_aiv_cap=32,
        default_w8a8_attn=True,
        bmm_max_rows=20,
    ),
    "ascend910_9392": Ascend910CVariantSpec(
        soc_name="Ascend910_9392",
        aic_cores=24,
        aiv_cores=48,
        ub_kib=192,
        l2_mib=192,
        aux_stream_aiv_cap=40,
        default_w8a8_attn=False,
        bmm_max_rows=80,
    ),
}


def resolve_ascend_910c_variant(
    soc_or_aiv: str | int,
) -> Ascend910CVariantSpec:
    """Resolve an Ascend 910C sub-variant by SoC name (`Ascend910_9362`/`9392`) or AIV count."""
    if isinstance(soc_or_aiv, int):
        if soc_or_aiv >= 48:
            return ASCEND_910C_VARIANTS["ascend910_9392"]
        if soc_or_aiv > 0:
            return ASCEND_910C_VARIANTS["ascend910_9362"]
        raise ValueError(f"Invalid Ascend 910C AIV core count: {soc_or_aiv}")
    norm = soc_or_aiv.strip().lower().replace("-", "_")
    if norm in ASCEND_910C_VARIANTS:
        return ASCEND_910C_VARIANTS[norm]
    if "9392" in norm or "9391" in norm:
        return ASCEND_910C_VARIANTS["ascend910_9392"]
    if any(tok in norm for tok in ("9362", "9363", "9372", "9381", "9382")):
        return ASCEND_910C_VARIANTS["ascend910_9362"]
    raise KeyError(
        f"Unknown Ascend 910C variant {soc_or_aiv!r}; known: {sorted(ASCEND_910C_VARIANTS)}"
    )


register_accelerator(
    AcceleratorSpec(
        name="huawei_ascend_910c",
        vendor="huawei",
        arch="ascend_910c",
        runtime="cann-9.3+hccl+ascendc",
        interconnect="hccs_16die",
        default_world_size=16,
        docker_backend="ascend",
        cache_env_vars=(
            "ASCEND_CACHE_PATH",
            "TORCH_EXTENSIONS_DIR",
            "PYTORCH_NPU_ALLOC_CONF",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=256,
            warpgroup_setmaxnreg_cap=None,
            has_tensor_memory=False,
            mma_execution_model="ascend_cube_fractal_nz",
            spill_audit_tool="msprof",
            pipeline_priors=(
                "cube_16x16_fractal_nz_tiling",
                "ub_192kib_32b_aligned_dma",
                "hccs_16die_sio_ring_hierarchy",
                "acl_graph_zero_host_sync",
                "dual_die_global_slice_binding",
                "soc_aiv_gated_w8a8_attn",
            ),
            peak_hbm_bw_gb_s=3200.0,
            peak_dense_bf16_tflops=800.0,
        ),
    ),
    aliases=(
        "910c",
        "ascend910c",
        "npu_910c",
        "cann",
        "ascend910_93",
        "ascend910_9362",
        "ascend910_9392",
        "atlas_a3",
    ),
)

register_accelerator(
    AcceleratorSpec(
        name="huawei_ascend_950pr",
        vendor="huawei",
        arch="ascend_950pr",
        runtime="cann-9.2+hccl+ascendc",
        interconnect="hccs_8npu",
        default_world_size=8,
        docker_backend="ascend",
        cache_env_vars=(
            "ASCEND_CACHE_PATH",
            "TORCH_EXTENSIONS_DIR",
            "PYTORCH_NPU_ALLOC_CONF",
        ),
        microarch=RegisterMicroarchSpec(
            regs_per_sm=65536,
            max_regs_per_thread=256,
            warpgroup_setmaxnreg_cap=None,
            has_tensor_memory=False,
            mma_execution_model="ascend_arch35_cube_fp8_nz",
            spill_audit_tool="msprof",
            pipeline_priors=(
                "arch35_28aic_56aiv_112mb_l2",
                "megamoe_shared_expert_fusion",
                "acl_graph_zero_host_sync",
                "bf16_nz_wq_b_wo_a_over_w8a8",
            ),
            peak_hbm_bw_gb_s=3200.0,
            peak_dense_bf16_tflops=1000.0,
        ),
    ),
    aliases=(
        "950pr",
        "ascend950pr",
        "ascend950pr_957c",
        "ascend950",
        "npu_950",
        "atlas_a5",
    ),
)

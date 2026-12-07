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


# Backward-compatible alias for legacy callers importing `HardwareProfile` from `evolith.hardware`
HardwareProfile = AcceleratorSpec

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


register_hardware = register_accelerator


def get_accelerator(name: str) -> AcceleratorSpec:
    if name not in _HARDWARE_REGISTRY:
        available = sorted(_HARDWARE_REGISTRY)
        raise KeyError(f"Unknown hardware profile {name!r}; available: {available}")
    return _HARDWARE_REGISTRY[name]


get_hardware = get_accelerator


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


resolve_hardware_by_arch = resolve_accelerator_by_arch


def list_accelerators() -> list[AcceleratorSpec]:
    return [_HARDWARE_REGISTRY[k] for k in sorted(_HARDWARE_REGISTRY)]


list_hardware = list_accelerators


register_hardware(
    HardwareProfile(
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

register_hardware(
    HardwareProfile(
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

register_hardware(
    HardwareProfile(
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

register_hardware(
    HardwareProfile(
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

register_hardware(
    HardwareProfile(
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

register_hardware(
    HardwareProfile(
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

register_hardware(
    HardwareProfile(
        name="huawei_ascend_910c",
        vendor="huawei",
        arch="ascend_910c",
        runtime="cann-8.x+hccl+ascendc",
        interconnect="hccs_16die",
        default_world_size=16,
        docker_backend="ascend",
        cache_env_vars=(
            "ASCEND_CACHE_PATH",
            "TORCH_EXTENSIONS_DIR",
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
                "hccs_16die_sio_ring_hierarchy",
                "acl_graph_zero_host_sync",
            ),
            peak_hbm_bw_gb_s=3200.0,
            peak_dense_bf16_tflops=800.0,
        ),
    ),
    aliases=("910c", "ascend910c", "npu_910c", "cann"),
)

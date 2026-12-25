"""XEngineDeploymentProfile & BenchmarkProfile abstraction for multi-GPU Evolith × xengine.

Decouples Evolith's RSI loop, formal resource bounds, reflection cards, and remote
runner from hardcoded `8× RTX 6000D (SM120, TP=8)` assumptions so campaigns can
target SM120 (`PP=2×TP=4` / `TP=8` / `RTX 5090`), SM90 (`H100/H200`), or SM100 (`B200`)
with isolated lineage state and auto-probed topology metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from evolith.core.topology import PrecisionTrack, TopologySpec
from evolith.hardware import AcceleratorSpec, resolve_accelerator_by_arch


class BenchmarkProfile(BaseModel):
    profile_id: str
    description: str
    screen_tiers: str
    verify_tiers: str
    regime_phase: Literal["decode", "prefill", "mixed", "speculative"] = "mixed"
    precision_track: PrecisionTrack = PrecisionTrack.LOSSLESS
    num_kv_pages: int = Field(default=2560, ge=64)
    max_pages_per_seq: int = Field(default=256, ge=16)
    max_step_tokens: int = Field(default=4096, ge=192)
    env_overrides: dict[str, str] = Field(default_factory=dict)


BUILTIN_BENCHMARK_PROFILES: dict[str, BenchmarkProfile] = {
    "short-throughput": BenchmarkProfile(
        profile_id="short-throughput",
        description="Fast synthetic 512/1024-token multi-concurrency throughput & latency ladder",
        screen_tiers="in512_c1:1:8:512:64;in512_c32:32:64:512:64",
        verify_tiers=(
            "in512_c16:16:48:512:256;in512_c128:128:256:512:256;"
            "in1024_c32:32:200:1024:256;in1024_c128:128:400:1024:256"
        ),
        regime_phase="mixed",
        num_kv_pages=2560,
        max_pages_per_seq=256,
    ),
    "longctx-tp8": BenchmarkProfile(
        profile_id="longctx-tp8",
        description="TP=8 8K–32K long-context prefill & decode ladder within single-stage KV budget",
        screen_tiers="ctx8k_c2:2:4:8192:64;ctx16k_c8:8:16:16384:64",
        verify_tiers=(
            "ctx8k_c16:16:32:8192:128;ctx16k_c12:12:24:16384:128;"
            "ctx32k_c4:4:8:32768:128;ctx32k_c8:8:16:32768:128"
        ),
        regime_phase="prefill",
        num_kv_pages=2560,
        max_pages_per_seq=264,
        env_overrides={
            "XENGINE_MAX_MODEL_LEN": "33792",
        },
    ),
    "longctx-agent": BenchmarkProfile(
        profile_id="longctx-agent",
        description="Long-context Coding-Agent 8K–32K chunked prefill, APC & speculative decode tiers",
        screen_tiers="ctx8k_c1:1:4:8192:64;ctx16k_c10:10:20:16384:64",
        verify_tiers=(
            "ctx8k_c16:16:32:8192:128;ctx16k_c20:20:40:16384:128;"
            "ctx32k_c10:10:20:32768:128;ctx32k_c20:20:40:32768:128"
        ),
        regime_phase="prefill",
        num_kv_pages=6144,
        max_pages_per_seq=264,
        env_overrides={
            "XENGINE_MAX_MODEL_LEN": "33792",
        },
    ),
    "spec-dspark": BenchmarkProfile(
        profile_id="spec-dspark",
        description="Low-to-medium concurrency speculative decoding ladder (DSpark draft+verify)",
        screen_tiers="spec_c1:1:8:512:128;spec_c8:8:24:512:128",
        verify_tiers=(
            "spec_c2:2:12:512:256;spec_c4:4:16:512:256;spec_c16:16:48:1024:256"
        ),
        regime_phase="speculative",
        num_kv_pages=2560,
        max_pages_per_seq=256,
        env_overrides={
            "XENGINE_SPEC_METHOD": "dspark",
            "XENGINE_NUM_SPEC_TOKENS": "5",
        },
    ),
    "cold-prefill": BenchmarkProfile(
        profile_id="cold-prefill",
        description="Single-sequence 8K–32K cold-start TTFT & pure-prefill throughput ladder",
        screen_tiers="prefill8k_c1:1:4:8192:16;prefill16k_c1:1:4:16384:16",
        verify_tiers=(
            "prefill8k_v:1:6:8192:32;prefill16k_v:1:6:16384:32;prefill32k_v:1:4:32768:32"
        ),
        regime_phase="prefill",
        num_kv_pages=2560,
        max_pages_per_seq=264,
        max_step_tokens=8192,
        env_overrides={
            "XENGINE_MAX_MODEL_LEN": "33792",
        },
    ),
    "nvfp4-dp2tp4": BenchmarkProfile(
        profile_id="nvfp4-dp2tp4",
        description="Isolated CALIBRATED_LOSSY single-island TP=4 / dual-island DP=2xTP=4 NVFP4 ladder",
        screen_tiers="prefill8k_c1:1:4:8192:16;in512_c16_s:16:32:512:64",
        verify_tiers=(
            "prefill8k_v:1:6:8192:32;prefill16k_v:1:6:16384:32;"
            "in512_c16_v:16:48:512:128;in512_c32_v:32:64:512:128"
        ),
        regime_phase="mixed",
        precision_track=PrecisionTrack.CALIBRATED_LOSSY,
        num_kv_pages=768,
        max_pages_per_seq=144,
        max_step_tokens=8192,
        env_overrides={
            "XENGINE_MAX_MODEL_LEN": "18432",
            "XENGINE_ENGRAM_GPU_LAYERS": "0",
        },
    ),
    "ascend-dsv41-k4": BenchmarkProfile(
        profile_id="ascend-dsv41-k4",
        description="16-die Ascend 910C DeepSeek-V4.1-Flash DSpark K=4 serving ladder (b1/c10/c32/c64/l4k)",
        screen_tiers="b1:1:4:128:100;c32:32:64:128:100",
        verify_tiers=(
            "b1:1:4:128:100;c10:10:30:128:100;c32:32:64:128:100;"
            "c64:64:64:128:100;l4k:4:8:4096:100"
        ),
        regime_phase="speculative",
        num_kv_pages=2560,
        max_pages_per_seq=256,
        env_overrides={
            "XENGINE_BACKEND": "ascend",
            "XENGINE_SPEC_METHOD": "dspark",
            "XENGINE_NUM_SPEC_TOKENS": "4",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "TASK_QUEUE_ENABLE": "1",
        },
    ),
    "qwen4-5090-tp1": BenchmarkProfile(
        profile_id="qwen4-5090-tp1",
        description="Single-card RTX 5090 (32 GiB SM120, TP=1) Qwen4 MTP-3 serving ladder with PLE host offload",
        screen_tiers="in512_c1_s:1:8:512:64;in512_c8_s:8:24:512:64",
        verify_tiers=(
            "in512_c1_v:1:8:512:128;in512_c4_v:4:16:512:128;"
            "in512_c16_v:16:32:512:128;in1024_c8_v:8:24:1024:128"
        ),
        regime_phase="speculative",
        num_kv_pages=512,
        max_pages_per_seq=128,
        max_step_tokens=2048,
        env_overrides={
            "XENGINE_SPEC_METHOD": "mtp",
            "XENGINE_NUM_SPEC_TOKENS": "3",
            "XENGINE_QWEN4_PLE_OFFLOAD": "on",
        },
    ),
    "qwen4-5090-multi": BenchmarkProfile(
        profile_id="qwen4-5090-multi",
        description="Multi-card RTX 5090 (TP=2/4/8 or DP=2xTP=4, 32 GiB/GPU SM120) Qwen4 MTP-3 serving ladder",
        screen_tiers="in512_c1_s:1:8:512:64;in512_c32_s:32:64:512:64",
        verify_tiers=(
            "in512_c1_v:1:8:512:128;in512_c16_v:16:48:512:256;"
            "in512_c64_v:64:128:512:256;in1024_c32_v:32:96:1024:256"
        ),
        regime_phase="speculative",
        num_kv_pages=1536,
        max_pages_per_seq=256,
        max_step_tokens=4096,
        env_overrides={
            "XENGINE_SPEC_METHOD": "mtp",
            "XENGINE_NUM_SPEC_TOKENS": "3",
        },
    ),
    "ascend-950pr-qwen4-mtp3": BenchmarkProfile(
        profile_id="ascend-950pr-qwen4-mtp3",
        description="Ascend 950PR (84 GiB HBM, 28 AIC / 56 AIV) Qwen4 MTP-3 serving ladder",
        screen_tiers="in512_c1_s:1:8:512:64;in512_c16_s:16:32:512:64",
        verify_tiers=(
            "in512_c1_v:1:8:512:128;in512_c16_v:16:48:512:256;"
            "in512_c64_v:64:128:512:256;in1024_c32_v:32:96:1024:256"
        ),
        regime_phase="speculative",
        num_kv_pages=2560,
        max_pages_per_seq=256,
        max_step_tokens=4096,
        env_overrides={
            "XENGINE_BACKEND": "ascend",
            "XENGINE_SPEC_METHOD": "mtp",
            "XENGINE_NUM_SPEC_TOKENS": "3",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "TASK_QUEUE_ENABLE": "1",
        },
    ),
    "ascend-950pr-dsv41-k4": BenchmarkProfile(
        profile_id="ascend-950pr-dsv41-k4",
        description="8-NPU Ascend 950PR DeepSeek-V4.1-Flash DSpark K=4 serving ladder (b1/c10/c32/c64/l4k)",
        screen_tiers="b1:1:4:128:100;c32:32:64:128:100",
        verify_tiers=(
            "b1:1:4:128:100;c10:10:30:128:100;c32:32:64:128:100;"
            "c64:64:64:128:100;l4k:4:8:4096:100"
        ),
        regime_phase="speculative",
        num_kv_pages=2560,
        max_pages_per_seq=256,
        env_overrides={
            "XENGINE_BACKEND": "ascend",
            "XENGINE_SPEC_METHOD": "dspark",
            "XENGINE_NUM_SPEC_TOKENS": "4",
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "TASK_QUEUE_ENABLE": "1",
        },
    ),
    "bw1000-qwen4": BenchmarkProfile(
        profile_id="bw1000-qwen4",
        description="8x Hygon DCU BW1000_H (gfx936, HSW) Qwen4-35B-A3B BF16 serving ladder",
        screen_tiers="in128_c1:1:4:128:64;in512_c8:8:16:512:64",
        verify_tiers=(
            "in128_c1:1:4:128:128;in512_c1:1:4:512:128;in512_c8:8:16:512:128;"
            "in512_c32:32:32:512:128;in512_c64:64:64:512:128;in2560_c1:1:4:2560:128"
        ),
        regime_phase="decode",
        num_kv_pages=4096,
        max_pages_per_seq=512,
        env_overrides={
            "XENGINE_BACKEND": "dcu",
            "XENGINE_SPEC_METHOD": "none",
            "XENGINE_NUM_SPEC_TOKENS": "0",
            "XENGINE_DCU_AR_ALGO": "hsw_piecewise",
            "XENGINE_DCU_SKINNY_GEMV_MAX_M": "8",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
        },
    ),
}


class XEngineDeploymentProfile(BaseModel):
    """Composes chip microarchitecture (`AcceleratorSpec`) with deployment topology (`TopologySpec`)."""

    profile_id: str = "sm120-8x6000d-tp8"
    gpu_name: str = "NVIDIA RTX 6000D"
    gpu_arch: str = "sm120"
    compute_capability: str = "12.0"
    world_size: int = Field(default=8, ge=1)
    dp_size: int = Field(default=1, ge=1)
    tp_size: int = Field(default=8, ge=1)
    pp_size: int = Field(default=1, ge=1)
    ep_size: int = Field(default=1, ge=1)
    numa_nodes: int = Field(default=2, ge=1)
    vram_per_gpu_mib: int = Field(default=85651, ge=1024)
    interconnect: Literal[
        "pcie_pxb_dual_numa",
        "pcie_pxb_single_numa",
        "nvswitch",
        "pcie_sys",
        "icnlink_p2p",
        "hccs_16die",
        "hccs_8npu",
        "hsw_all2all",
        "unknown",
    ] = "pcie_pxb_dual_numa"
    kernel_backend_dir: str = "worker/xengine_worker/kernels_sm120"
    overlay_script: str = "scripts/prepare_sm120_overlay.sh"
    decode_pipeline_1f1b: bool = False
    max_single_pxb_bytes: int = 180 * 1024 * 1024
    max_pp1_pxb_bytes: int = 256 * 1024 * 1024
    max_pp2_pxb_bytes: int = 384 * 1024 * 1024

    @model_validator(mode="after")
    def _validate_parallel_product(self) -> XEngineDeploymentProfile:
        expected_world = self.dp_size * self.tp_size * self.pp_size
        if self.world_size != expected_world:
            raise ValueError(
                f"XEngineDeploymentProfile `{self.profile_id}` world_size={self.world_size} "
                f"must equal dp_size*tp_size*pp_size ({self.dp_size}*{self.tp_size}*{self.pp_size}={expected_world})"
            )
        return self

    def topology_spec(self) -> TopologySpec:
        """Return the engine-agnostic `TopologySpec` for this deployment profile."""
        return TopologySpec(
            dp_size=self.dp_size,
            tp_size=self.tp_size,
            pp_size=self.pp_size,
            ep_size=self.ep_size,
            numa_nodes=self.numa_nodes,
            interconnect=self.interconnect,
            decode_pipeline_1f1b=self.decode_pipeline_1f1b,
        )

    def canonical_accelerator_spec(self) -> AcceleratorSpec:
        """Resolve the canonical `AcceleratorSpec` from `evolith.hardware`."""
        return resolve_accelerator_by_arch(self.gpu_arch)

    def canonical_topology_key(self) -> str:
        """Return the canonical `InvalidationFingerprint.topology_key` for this deployment."""
        if self.pp_size == 1 and self.dp_size > 1 and self.ep_size > 1:
            return f"dp{self.dp_size}_tp{self.tp_size}_ep{self.ep_size}"
        if self.pp_size == 1 and self.dp_size > 1:
            return f"dp{self.dp_size}_tp{self.tp_size}"
        if self.pp_size == 1 and self.ep_size > 1:
            return f"tp{self.tp_size}_ep{self.ep_size}"
        return f"pp{self.pp_size}_tp{self.tp_size}"


BUILTIN_HARDWARE_PROFILES: dict[str, XEngineDeploymentProfile] = {
    "sm120-1x6000d-tp1": XEngineDeploymentProfile(
        profile_id="sm120-1x6000d-tp1",
        gpu_name="NVIDIA RTX 6000D",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=1,
        tp_size=1,
        pp_size=1,
        numa_nodes=1,
        vram_per_gpu_mib=85651,
        interconnect="pcie_pxb_single_numa",
    ),
    "sm120-2x6000d-tp2": XEngineDeploymentProfile(
        profile_id="sm120-2x6000d-tp2",
        gpu_name="NVIDIA RTX 6000D",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=2,
        tp_size=2,
        pp_size=1,
        numa_nodes=1,
        vram_per_gpu_mib=85651,
        interconnect="pcie_pxb_single_numa",
    ),
    "bw1000-8xhcu-tp8": XEngineDeploymentProfile(
        profile_id="bw1000-8xhcu-tp8",
        gpu_name="Hygon DCU BW1000_H (8-HCU)",
        gpu_arch="gfx936",
        compute_capability="gfx936",
        world_size=8,
        dp_size=1,
        tp_size=8,
        pp_size=1,
        ep_size=8,
        numa_nodes=2,
        vram_per_gpu_mib=65520,
        interconnect="hsw_all2all",
        kernel_backend_dir="worker/xengine_worker/kernels_dcu",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "sm120-4x6000d-tp4": XEngineDeploymentProfile(
        profile_id="sm120-4x6000d-tp4",
        gpu_name="NVIDIA RTX 6000D",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=4,
        tp_size=4,
        pp_size=1,
        numa_nodes=1,
        vram_per_gpu_mib=85651,
        interconnect="pcie_pxb_single_numa",
    ),
    "sm120-8x6000d-tp8": XEngineDeploymentProfile(
        profile_id="sm120-8x6000d-tp8",
        gpu_name="NVIDIA RTX 6000D",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=8,
        tp_size=8,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=85651,
        interconnect="pcie_pxb_dual_numa",
    ),
    "sm120-8x6000d-pp2tp4": XEngineDeploymentProfile(
        profile_id="sm120-8x6000d-pp2tp4",
        gpu_name="NVIDIA RTX 6000D",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=8,
        tp_size=4,
        pp_size=2,
        numa_nodes=2,
        vram_per_gpu_mib=85651,
        interconnect="pcie_pxb_dual_numa",
        decode_pipeline_1f1b=True,
    ),
    "sm120-8x6000d-dp2tp4": XEngineDeploymentProfile(
        profile_id="sm120-8x6000d-dp2tp4",
        gpu_name="NVIDIA RTX 6000D",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=8,
        dp_size=2,
        tp_size=4,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=85651,
        interconnect="pcie_pxb_single_numa",
    ),
    "sm120-1x5090-tp1": XEngineDeploymentProfile(
        profile_id="sm120-1x5090-tp1",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=1,
        tp_size=1,
        pp_size=1,
        numa_nodes=1,
        vram_per_gpu_mib=32607,
        interconnect="pcie_pxb_single_numa",
        max_single_pxb_bytes=128 * 1024 * 1024,
        max_pp1_pxb_bytes=160 * 1024 * 1024,
        max_pp2_pxb_bytes=256 * 1024 * 1024,
    ),
    "sm120-2x5090-tp2": XEngineDeploymentProfile(
        profile_id="sm120-2x5090-tp2",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=2,
        tp_size=2,
        pp_size=1,
        numa_nodes=1,
        vram_per_gpu_mib=32607,
        interconnect="pcie_pxb_single_numa",
        max_single_pxb_bytes=128 * 1024 * 1024,
        max_pp1_pxb_bytes=160 * 1024 * 1024,
        max_pp2_pxb_bytes=256 * 1024 * 1024,
    ),
    "sm120-4x5090-tp4": XEngineDeploymentProfile(
        profile_id="sm120-4x5090-tp4",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=4,
        tp_size=4,
        pp_size=1,
        numa_nodes=1,
        vram_per_gpu_mib=32607,
        interconnect="pcie_pxb_single_numa",
        max_single_pxb_bytes=128 * 1024 * 1024,
        max_pp1_pxb_bytes=160 * 1024 * 1024,
        max_pp2_pxb_bytes=256 * 1024 * 1024,
    ),
    "sm120-8x5090-tp8": XEngineDeploymentProfile(
        profile_id="sm120-8x5090-tp8",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=8,
        tp_size=8,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=32607,
        interconnect="pcie_pxb_dual_numa",
        max_single_pxb_bytes=128 * 1024 * 1024,
        max_pp1_pxb_bytes=160 * 1024 * 1024,
        max_pp2_pxb_bytes=256 * 1024 * 1024,
    ),
    "sm120-8x5090-pp2tp4": XEngineDeploymentProfile(
        profile_id="sm120-8x5090-pp2tp4",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=8,
        tp_size=4,
        pp_size=2,
        numa_nodes=2,
        vram_per_gpu_mib=32607,
        interconnect="pcie_pxb_dual_numa",
        decode_pipeline_1f1b=True,
        max_single_pxb_bytes=128 * 1024 * 1024,
        max_pp1_pxb_bytes=160 * 1024 * 1024,
        max_pp2_pxb_bytes=256 * 1024 * 1024,
    ),
    "sm120-8x5090-dp2tp4": XEngineDeploymentProfile(
        profile_id="sm120-8x5090-dp2tp4",
        gpu_name="NVIDIA GeForce RTX 5090",
        gpu_arch="sm120",
        compute_capability="12.0",
        world_size=8,
        dp_size=2,
        tp_size=4,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=32607,
        interconnect="pcie_pxb_single_numa",
        max_single_pxb_bytes=128 * 1024 * 1024,
        max_pp1_pxb_bytes=160 * 1024 * 1024,
        max_pp2_pxb_bytes=256 * 1024 * 1024,
    ),
    "sm90-8xh100-tp8": XEngineDeploymentProfile(
        profile_id="sm90-8xh100-tp8",
        gpu_name="NVIDIA H100 80GB HBM3",
        gpu_arch="sm90",
        compute_capability="9.0",
        world_size=8,
        tp_size=8,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=81559,
        interconnect="nvswitch",
        kernel_backend_dir="worker/xengine_worker/kernels_sm90",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "sm100-8xb200-tp8": XEngineDeploymentProfile(
        profile_id="sm100-8xb200-tp8",
        gpu_name="NVIDIA B200",
        gpu_arch="sm100",
        compute_capability="10.0",
        world_size=8,
        tp_size=8,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=183359,
        interconnect="nvswitch",
        kernel_backend_dir="worker/xengine_worker/kernels_sm100",
        overlay_script="",
        max_single_pxb_bytes=512 * 1024 * 1024,
        max_pp1_pxb_bytes=512 * 1024 * 1024,
        max_pp2_pxb_bytes=768 * 1024 * 1024,
    ),
    "ppu-8xzw810e-tp8": XEngineDeploymentProfile(
        profile_id="ppu-8xzw810e-tp8",
        gpu_name="T-Head PPU-ZW810E",
        gpu_arch="ppu_zw810e",
        compute_capability="ppu001",
        world_size=8,
        tp_size=8,
        pp_size=1,
        numa_nodes=2,
        vram_per_gpu_mib=98304,
        interconnect="icnlink_p2p",
        kernel_backend_dir="worker/xengine_worker/kernels_sail",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-16x910c-tp16": XEngineDeploymentProfile(
        profile_id="ascend-16x910c-tp16",
        gpu_name="Huawei Ascend 910C (16-Die)",
        gpu_arch="ascend_910c",
        compute_capability="910c",
        world_size=16,
        tp_size=16,
        pp_size=1,
        ep_size=16,
        numa_nodes=2,
        vram_per_gpu_mib=62740,
        interconnect="hccs_16die",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-16x910c-dp2tp8-ep16": XEngineDeploymentProfile(
        profile_id="ascend-16x910c-dp2tp8-ep16",
        gpu_name="Huawei Ascend 910C (16-Die DP2xTP8+EP16)",
        gpu_arch="ascend_910c",
        compute_capability="ascend910_9392",
        world_size=16,
        dp_size=2,
        tp_size=8,
        pp_size=1,
        ep_size=16,
        numa_nodes=2,
        vram_per_gpu_mib=62740,
        interconnect="hccs_16die",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-16x910c-dp4tp4-ep16": XEngineDeploymentProfile(
        profile_id="ascend-16x910c-dp4tp4-ep16",
        gpu_name="Huawei Ascend 910C (16-Die DP4xTP4+EP16)",
        gpu_arch="ascend_910c",
        compute_capability="ascend910_9392",
        world_size=16,
        dp_size=4,
        tp_size=4,
        pp_size=1,
        ep_size=16,
        numa_nodes=2,
        vram_per_gpu_mib=62740,
        interconnect="hccs_16die",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-2x950pr-tp2": XEngineDeploymentProfile(
        profile_id="ascend-2x950pr-tp2",
        gpu_name="Huawei Ascend 950PR (2-NPU)",
        gpu_arch="ascend_950pr",
        compute_capability="ascend950pr",
        world_size=2,
        tp_size=2,
        pp_size=1,
        ep_size=2,
        numa_nodes=1,
        vram_per_gpu_mib=86016,
        interconnect="hccs_8npu",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-4x950pr-tp4": XEngineDeploymentProfile(
        profile_id="ascend-4x950pr-tp4",
        gpu_name="Huawei Ascend 950PR (4-NPU)",
        gpu_arch="ascend_950pr",
        compute_capability="ascend950pr",
        world_size=4,
        tp_size=4,
        pp_size=1,
        ep_size=4,
        numa_nodes=1,
        vram_per_gpu_mib=86016,
        interconnect="hccs_8npu",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-8x950pr-tp8": XEngineDeploymentProfile(
        profile_id="ascend-8x950pr-tp8",
        gpu_name="Huawei Ascend 950PR (8-NPU)",
        gpu_arch="ascend_950pr",
        compute_capability="ascend950pr",
        world_size=8,
        tp_size=8,
        pp_size=1,
        ep_size=8,
        numa_nodes=2,
        vram_per_gpu_mib=86016,
        interconnect="hccs_8npu",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
    "ascend-8x950pr-dp2tp4-ep8": XEngineDeploymentProfile(
        profile_id="ascend-8x950pr-dp2tp4-ep8",
        gpu_name="Huawei Ascend 950PR (8-NPU DP2xTP4+EP8)",
        gpu_arch="ascend_950pr",
        compute_capability="ascend950pr",
        world_size=8,
        dp_size=2,
        tp_size=4,
        pp_size=1,
        ep_size=8,
        numa_nodes=2,
        vram_per_gpu_mib=86016,
        interconnect="hccs_8npu",
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    ),
}


def resolve_hardware_profile(
    profile_key: str, *, state_dir: Path | None = None
) -> XEngineDeploymentProfile:
    key = profile_key.strip().lower()
    if state_dir is not None and key in ("auto", "probed"):
        probed = state_dir / "hardware-profile.json"
        if probed.is_file():
            return XEngineDeploymentProfile.model_validate_json(probed.read_text(encoding="utf-8"))
        if key == "auto":
            return BUILTIN_HARDWARE_PROFILES["sm120-8x6000d-tp8"]
    if key in BUILTIN_HARDWARE_PROFILES:
        return BUILTIN_HARDWARE_PROFILES[key]
    p = Path(profile_key).expanduser()
    if p.is_file():
        return XEngineDeploymentProfile.model_validate_json(p.read_text(encoding="utf-8"))
    valid = ", ".join(["auto", *BUILTIN_HARDWARE_PROFILES])
    raise ValueError(f"Unknown hardware profile `{profile_key}`; valid presets: {valid}")


def resolve_benchmark_profile(profile_key: str) -> BenchmarkProfile:
    key = profile_key.strip().lower()
    if key in BUILTIN_BENCHMARK_PROFILES:
        return BUILTIN_BENCHMARK_PROFILES[key]
    valid = ", ".join(BUILTIN_BENCHMARK_PROFILES)
    raise ValueError(f"Unknown benchmark profile `{profile_key}`; valid presets: {valid}")


def infer_hardware_profile_from_probe(
    nvidia_smi_csv: str,
    topo_text: str,
    *,
    prefer_pp2_on_dual_socket_pcie: bool = True,
) -> XEngineDeploymentProfile:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,compute_cap` + `topo -m` output."""
    rows = [ln.strip() for ln in nvidia_smi_csv.splitlines() if ln.strip()]
    if not rows:
        raise ValueError("Empty nvidia-smi GPU query output")

    world_size = len(rows)
    parts = [p.strip() for p in rows[0].split(",")]
    gpu_name = parts[1] if len(parts) > 1 else "Unknown GPU"
    mem_raw = parts[2].split()[0] if len(parts) > 2 else "81920"
    vram_mib = int(float(mem_raw))
    cc = parts[3] if len(parts) > 3 else "12.0"
    major_minor = cc.replace(".", "")
    if cc.startswith("12."):
        arch = "sm120"
    elif cc.startswith("10."):
        arch = "sm100"
    elif cc.startswith("9."):
        arch = "sm90"
    else:
        arch = f"sm{major_minor}"

    has_nvlink = "NV" in topo_text and any(tok.startswith("NV") and tok[2:].isdigit() for tok in topo_text.split())
    has_sys = "\tSYS" in topo_text or " SYS " in topo_text
    has_pxb = "\tPXB" in topo_text or " PXB " in topo_text

    if world_size == 1:
        interconnect: Literal["pcie_pxb_dual_numa", "pcie_pxb_single_numa", "nvswitch", "pcie_sys"] = (
            "pcie_pxb_single_numa"
        )
        numa_nodes = 1
    elif has_nvlink:
        interconnect = "nvswitch"
        numa_nodes = 2 if has_sys else 1
    elif has_pxb and has_sys:
        interconnect = "pcie_pxb_dual_numa"
        numa_nodes = 2
    elif has_pxb:
        interconnect = "pcie_pxb_single_numa"
        numa_nodes = 1
    else:
        interconnect = "pcie_sys"
        numa_nodes = 2 if has_sys else 1

    use_pp2 = (
        prefer_pp2_on_dual_socket_pcie
        and world_size == 8
        and interconnect == "pcie_pxb_dual_numa"
        and vram_mib >= 60000
    )
    pp_size = 2 if use_pp2 else 1
    tp_size = max(1, world_size // pp_size)
    short_gpu = (
        "6000d"
        if "6000D" in gpu_name
        else ("5090" if "5090" in gpu_name else ("h100" if "H100" in gpu_name else ("b200" if "B200" in gpu_name else "gpu")))
    )
    topo_tag = f"pp{pp_size}tp{tp_size}" if pp_size > 1 else f"tp{tp_size}"
    profile_id = f"{arch}-{world_size}x{short_gpu}-{topo_tag}"

    single_pxb = 128 * 1024 * 1024 if vram_mib < 40000 else 180 * 1024 * 1024
    pp1_pxb = 160 * 1024 * 1024 if vram_mib < 40000 else 256 * 1024 * 1024
    pp2_pxb = 256 * 1024 * 1024 if vram_mib < 40000 else 384 * 1024 * 1024
    overlay = "scripts/prepare_sm120_overlay.sh" if arch == "sm120" else ""

    return XEngineDeploymentProfile(
        profile_id=profile_id,
        gpu_name=gpu_name,
        gpu_arch=arch,
        compute_capability=cc,
        world_size=world_size,
        tp_size=tp_size,
        pp_size=pp_size,
        numa_nodes=numa_nodes,
        vram_per_gpu_mib=vram_mib,
        interconnect=interconnect,
        kernel_backend_dir=f"worker/xengine_worker/kernels_{arch}",
        overlay_script=overlay,
        decode_pipeline_1f1b=use_pp2,
        max_single_pxb_bytes=single_pxb,
        max_pp1_pxb_bytes=pp1_pxb,
        max_pp2_pxb_bytes=pp2_pxb,
    )


def infer_ascend_hardware_profile_from_probe(
    npu_smi_info: str,
    *,
    dp_size: int = 2,
) -> XEngineDeploymentProfile:
    """Parse `npu-smi info` output into a canonical Ascend 910C or 950PR `XEngineDeploymentProfile`."""
    import re

    die_records: list[tuple[str, int]] = []
    current_name = "Ascend910_93"
    for line in npu_smi_info.splitlines():
        m_hdr_910 = re.match(r"^\|\s*\d+\s+((?:Ascend)?910\S*)\s+\|", line)
        if m_hdr_910:
            current_name = m_hdr_910.group(1).strip()
            continue
        m_hdr_950 = re.match(r"^\|\s*\d+\s*\|\s*((?:Ascend)?950\S*)\s*\|", line)
        if m_hdr_950:
            current_name = m_hdr_950.group(1).strip()
            continue
        m_chip_910 = re.match(r"^\|\s*\d+\s+\d+\s+\|", line)
        m_chip_950 = re.match(
            r"^\|\s*\|\s*\|\s*[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d+\s*\|",
            line,
        )
        m_hbm = re.search(r"(\d+)\s*/\s*(\d+)\s*\|$", line)
        if (m_chip_910 or m_chip_950) and m_hbm:
            total_mib = int(m_hbm.group(2))
            die_records.append((current_name, total_mib))

    if not die_records:
        raise ValueError("Empty or unrecognized `npu-smi info` output")

    world_size = len(die_records)
    soc_name = die_records[0][0]
    soc_low = soc_name.lower()
    is_950 = "950" in soc_low
    default_vram = 86016 if is_950 else 62740
    vram_mib = min((mem for _, mem in die_records if mem > 0), default=default_vram)
    eff_dp = dp_size if (dp_size >= 1 and world_size % dp_size == 0) else 1
    tp_size = world_size // eff_dp
    if is_950:
        cc = "ascend950pr"
        gpu_arch = "ascend_950pr"
        interconnect: Literal["hccs_16die", "hccs_8npu"] = "hccs_8npu"
        chip_tag = "950pr"
        unit_label = "NPU"
    else:
        gpu_arch = "ascend_910c"
        interconnect = "hccs_16die"
        chip_tag = "910c"
        unit_label = "Die"
        if "9392" in soc_low or "9391" in soc_low:
            cc = "ascend910_9392"
        elif any(tok in soc_low for tok in ("9362", "9363", "9372", "9381", "9382")):
            cc = "ascend910_9362"
        else:
            cc = "910c"

    topo_tag = f"dp{eff_dp}tp{tp_size}-ep{world_size}" if eff_dp > 1 else f"tp{tp_size}"
    return XEngineDeploymentProfile(
        profile_id=f"ascend-{world_size}x{chip_tag}-{topo_tag}",
        gpu_name=f"Huawei {soc_name} ({world_size}-{unit_label})",
        gpu_arch=gpu_arch,
        compute_capability=cc,
        world_size=world_size,
        dp_size=eff_dp,
        tp_size=tp_size,
        pp_size=1,
        ep_size=world_size,
        numa_nodes=2 if world_size >= 8 else 1,
        vram_per_gpu_mib=vram_mib,
        interconnect=interconnect,
        kernel_backend_dir="worker/xengine_worker/kernels_ascend",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    )


def _parse_dcu_interconnect_from_topo(
    hy_smi_topo_output: str,
    expected_hcu_ids: list[int],
) -> Literal["hsw_all2all", "pcie_sys", "unknown"]:
    """Strictly parse the N x N `hy-smi --showtopo` connectivity matrix.

    Returns `"hsw_all2all"` only when all `N` expected devices appear with complete
    `N`-column rows and every off-diagonal device pair (`N * (N - 1)` links) is HSW.
    Empty, incomplete, or conflicting duplicate device rows fail stop as `"unknown"`;
    complete matrices with any non-HSW off-diagonal link (including HSW+SYS islands)
    return `"pcie_sys"`.
    """
    import re

    topo_clean = hy_smi_topo_output.strip()
    if not topo_clean:
        return "unknown"

    unique_ids = sorted(set(expected_hcu_ids))
    n = len(unique_ids)
    if n <= 1:
        return "pcie_sys"

    # Parse matrix rows like `HCU[0]  None  HSW  HSW ...` or `HCU0  X  HSW  HSW ...`,
    # ignoring header rows (`HCU0  HCU1  HCU2 ...`) and non-matrix legend lines.
    row_links: dict[int, list[str]] = {}
    for raw_line in topo_clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_row = re.match(r"^(?:HCU|DCU|GPU)\[?(\d+)\]?\s+(.+)$", line, flags=re.IGNORECASE)
        if not m_row:
            continue
        row_id = int(m_row.group(1))
        tokens = m_row.group(2).split()
        # Skip header line whose cells are device labels (`HCU1`, `HCU[1]`, etc.).
        if tokens and re.fullmatch(r"(?:HCU|DCU|GPU)\[?\d+\]?", tokens[0], flags=re.IGNORECASE):
            continue
        if len(tokens) < n:
            return "unknown"
        # Take the first N device-link columns (ignore any trailing NUMA/CPU affinity columns).
        links = [tok.upper() for tok in tokens[:n]]
        if row_id in row_links:
            if row_links[row_id] != links:
                return "unknown"
            continue
        row_links[row_id] = links

    if any(dev_id not in row_links for dev_id in unique_ids):
        return "unknown"

    off_diag_links: list[str] = []
    for row_idx, dev_id in enumerate(unique_ids):
        cells = row_links[dev_id]
        for col_idx, link in enumerate(cells):
            if col_idx == row_idx:
                continue
            off_diag_links.append(link)

    if len(off_diag_links) != n * (n - 1):
        return "unknown"
    if all(re.fullmatch(r"HSW\d*", link) is not None for link in off_diag_links):
        return "hsw_all2all"
    return "pcie_sys"


def infer_dcu_hardware_profile_from_probe(
    hy_smi_output: str,
    *,
    hy_smi_mem_output: str = "",
    hy_smi_topo_output: str = "",
    dp_size: int = 1,
) -> XEngineDeploymentProfile:
    """Parse `hy-smi` / `--showmeminfo vram` / `--showtopo` into a BW1000 deployment profile."""
    import re

    hcu_ids: list[int] = []
    for line in hy_smi_output.splitlines():
        m_row = re.match(r"^\s*(\d+)\s+[\d.]+C\s+[\d.]+W\s+", line)
        if m_row:
            hcu_ids.append(int(m_row.group(1)))

    if not hcu_ids:
        for line in hy_smi_mem_output.splitlines():
            m_mem_id = re.match(r"^\s*HCU\[(\d+)\]\s*:\s*vram Total Memory", line)
            if m_mem_id:
                hcu_ids.append(int(m_mem_id.group(1)))

    if not hcu_ids:
        raise ValueError("Empty or unrecognized `hy-smi` output")

    vram_mibs: list[int] = []
    for line in hy_smi_mem_output.splitlines():
        m_vram = re.search(r"vram Total Memory \(MiB\):\s*(\d+)", line)
        if m_vram:
            vram_mibs.append(int(m_vram.group(1)))
    vram_mib = min(vram_mibs) if vram_mibs else 65520

    world_size = len(set(hcu_ids))
    eff_dp = dp_size if (dp_size >= 1 and world_size % dp_size == 0) else 1
    tp_size = world_size // eff_dp
    interconnect = _parse_dcu_interconnect_from_topo(hy_smi_topo_output, hcu_ids)
    topo_tag = f"dp{eff_dp}tp{tp_size}" if eff_dp > 1 else f"tp{tp_size}"

    return XEngineDeploymentProfile(
        profile_id=f"bw1000-{world_size}xhcu-{topo_tag}",
        gpu_name=f"Hygon DCU BW1000_H ({world_size}-HCU)",
        gpu_arch="gfx936",
        compute_capability="gfx936",
        world_size=world_size,
        dp_size=eff_dp,
        tp_size=tp_size,
        pp_size=1,
        ep_size=world_size,
        numa_nodes=2 if world_size >= 8 else 1,
        vram_per_gpu_mib=vram_mib,
        interconnect=interconnect,
        kernel_backend_dir="worker/xengine_worker/kernels_dcu",
        overlay_script="",
        max_single_pxb_bytes=256 * 1024 * 1024,
        max_pp1_pxb_bytes=384 * 1024 * 1024,
        max_pp2_pxb_bytes=512 * 1024 * 1024,
    )

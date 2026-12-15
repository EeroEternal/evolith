"""Pluggable inference engine target adapters and profile resolution."""

from evolith.targets.base import TargetRegistration
from evolith.targets.registry import (
    EvolutionProfile,
    get_target,
    list_targets,
    load_profile,
    register_target,
)
from evolith.targets.zstep.ascend import (
    ASCEND_910C_DSV41_TARGET,
    ASCEND_910C_QWEN38_FLASH_NEXT_TARGET,
    ASCEND_950PR_DSV41_TARGET,
    ASCEND_950PR_QWEN4_TARGET,
    Ascend910CPolicy,
    Ascend950PRPolicy,
    AscendDieCpuBinding,
    build_ascend_a3_cpu_binding_plan,
)
from evolith.targets.zstep.dcu import (
    DCU_BW1000_DSV41_TARGET,
    DCU_BW1000_QWEN35_TARGET,
    DCU_BW1000_QWEN4_TARGET,
    DcuBW1000Policy,
)
from evolith.targets.zstep.sail import SAIL_DSV41_TARGET, SailPolicy
from evolith.targets.zstep.sm120 import (
    SM120_DSV41_TARGET,
    SM120_QWEN35_TARGET,
    SM120_QWEN4_TARGET,
    Sm120Policy,
)

__all__ = [
    "ASCEND_910C_DSV41_TARGET",
    "ASCEND_910C_QWEN38_FLASH_NEXT_TARGET",
    "ASCEND_950PR_DSV41_TARGET",
    "ASCEND_950PR_QWEN4_TARGET",
    "Ascend910CPolicy",
    "Ascend950PRPolicy",
    "AscendDieCpuBinding",
    "DCU_BW1000_DSV41_TARGET",
    "DCU_BW1000_QWEN35_TARGET",
    "DCU_BW1000_QWEN4_TARGET",
    "DcuBW1000Policy",
    "EvolutionProfile",
    "SAIL_DSV41_TARGET",
    "SM120_DSV41_TARGET",
    "SM120_QWEN35_TARGET",
    "SM120_QWEN4_TARGET",
    "SailPolicy",
    "Sm120Policy",
    "TargetRegistration",
    "build_ascend_a3_cpu_binding_plan",
    "get_target",
    "list_targets",
    "load_profile",
    "register_target",
]

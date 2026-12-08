"""Hardware backend profiles, registry, and pluggable Hardware Skill Packs."""

from evolith.hardware.registry import (
    ASCEND_910C_VARIANTS,
    AcceleratorSpec,
    Ascend910CVariantSpec,
    HardwareProfile,
    RegisterMicroarchSpec,
    get_accelerator,
    get_hardware,
    list_accelerators,
    list_hardware,
    register_accelerator,
    register_hardware,
    resolve_accelerator_by_arch,
    resolve_ascend_910c_variant,
    resolve_hardware_by_arch,
)
from evolith.hardware.skill_packs import (
    BUILTIN_SKILL_PACKS,
    HardwareSkillPack,
    format_skill_pack_prompt,
    list_skill_packs,
    load_project_skill_packs,
    resolve_skill_pack,
)

__all__ = [
    "ASCEND_910C_VARIANTS",
    "AcceleratorSpec",
    "Ascend910CVariantSpec",
    "BUILTIN_SKILL_PACKS",
    "HardwareProfile",
    "HardwareSkillPack",
    "RegisterMicroarchSpec",
    "format_skill_pack_prompt",
    "get_accelerator",
    "get_hardware",
    "list_accelerators",
    "list_hardware",
    "list_skill_packs",
    "load_project_skill_packs",
    "register_accelerator",
    "register_hardware",
    "resolve_accelerator_by_arch",
    "resolve_ascend_910c_variant",
    "resolve_hardware_by_arch",
    "resolve_skill_pack",
]

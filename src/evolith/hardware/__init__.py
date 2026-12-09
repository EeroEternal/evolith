"""Hardware backend profiles, registry, and pluggable Hardware Skill Packs."""

from evolith.hardware.registry import (
    ASCEND_910C_VARIANTS,
    AcceleratorSpec,
    Ascend910CVariantSpec,
    RegisterMicroarchSpec,
    get_accelerator,
    list_accelerators,
    register_accelerator,
    resolve_accelerator_by_arch,
    resolve_ascend_910c_variant,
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
    "HardwareSkillPack",
    "RegisterMicroarchSpec",
    "format_skill_pack_prompt",
    "get_accelerator",
    "list_accelerators",
    "list_skill_packs",
    "load_project_skill_packs",
    "register_accelerator",
    "resolve_accelerator_by_arch",
    "resolve_ascend_910c_variant",
    "resolve_skill_pack",
]

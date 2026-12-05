"""Hardware backend profiles, registry, and pluggable Hardware Skill Packs."""

from evolith.hardware.registry import (
    AcceleratorSpec,
    HardwareProfile,
    RegisterMicroarchSpec,
    get_accelerator,
    get_hardware,
    list_accelerators,
    list_hardware,
    register_accelerator,
    register_hardware,
    resolve_accelerator_by_arch,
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
    "AcceleratorSpec",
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
    "resolve_hardware_by_arch",
    "resolve_skill_pack",
]

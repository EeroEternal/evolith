"""Hardware backend profiles and registry for multi-GPU Evolith evolution."""

from evolith.hardware.registry import (
    HardwareProfile,
    RegisterMicroarchSpec,
    get_hardware,
    list_hardware,
    register_hardware,
    resolve_hardware_by_arch,
)

__all__ = [
    "HardwareProfile",
    "RegisterMicroarchSpec",
    "get_hardware",
    "list_hardware",
    "register_hardware",
    "resolve_hardware_by_arch",
]

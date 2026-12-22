"""PTX-level symbolic 64-bit offset & Lachesis CFG sync verifier facade.

Implementation is modularized under `evolith.formal.ptx`.
"""

from __future__ import annotations

from evolith.formal.ptx import (
    PtxHazardKind,
    PtxModuleSignature,
    PtxSafetyFinding,
    PtxSafetyReport,
    audit_ptx_safety,
    canonicalize_output_param_grant,
    format_canonical_output_param_grant,
    inspect_ptx_module_signature,
    is_output_param_grant_subsumed,
)

__all__ = [
    "PtxHazardKind",
    "PtxModuleSignature",
    "PtxSafetyFinding",
    "PtxSafetyReport",
    "audit_ptx_safety",
    "canonicalize_output_param_grant",
    "format_canonical_output_param_grant",
    "inspect_ptx_module_signature",
    "is_output_param_grant_subsumed",
]

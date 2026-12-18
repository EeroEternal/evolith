from __future__ import annotations

from evolith.targets.base import TargetRegistration
from evolith.targets.registry import register_target
from evolith.targets.xengine.sail_evolution import (
    DEFAULT_SAIL_CONTAINER_IMAGE,
    SUPPORTED_SAIL_FAMILIES,
    SailPolicy,
    XEngineSailEvolution,
    XEngineSailEvolutionConfig,
    compose_sail_proposals,
    family_candidates,
    ordered_sail_targets,
)

SAIL_DSV41_TARGET = register_target(
    TargetRegistration(
        engine="xengine",
        hardware="thead_ppu_zw810e",
        model_family="deepseek_v41",
        supported_operator_families=(
            "moe_experts",
            "sparse_attn",
            "mhc_mixes",
            "icn_allreduce",
            "attn_qkv_o_proj",
            "engram_compressor_indexer",
            "lm_head",
        ),
        evolution_mode="policy_search",
        entrypoint="evolith.targets.xengine.sail:XEngineSailEvolution",
        supported_precision_tracks=("lossless",),
        policy_schema="SailPolicy",
    )
)

__all__ = [
    "DEFAULT_SAIL_CONTAINER_IMAGE",
    "SAIL_DSV41_TARGET",
    "SUPPORTED_SAIL_FAMILIES",
    "SailPolicy",
    "XEngineSailEvolution",
    "XEngineSailEvolutionConfig",
    "compose_sail_proposals",
    "family_candidates",
    "ordered_sail_targets",
]

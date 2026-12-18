from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import re
from typing import Any

from evolith.targets.xengine.ascend import Ascend910CPolicy, Ascend950PRPolicy
from evolith.targets.xengine.dcu import DcuBW1000Policy
from evolith.targets.xengine.sail import SailPolicy
from evolith.targets.registry import EvolutionProfile, load_profile
from evolith.targets.xengine.sm120 import Sm120Policy

_RAW_ENV_KEY_RE = re.compile(
    r"^(?:XENGINE|FLASHINFER|PRIMS|HCCL|ASCEND|PYTORCH_NPU|PYTORCH_CUDA|HSA|NCCL|TASK_QUEUE)_[A-Z0-9_]+$"
)
_BACKEND_BY_DOCKER: dict[str, str] = {
    "sail": "sail",
    "ascend": "ascend",
    "dcu": "dcu",
}
_FALSY_OR_UNSET_ENV_VALUES: frozenset[str] = frozenset({"", "0", "false", "no", "off"})
_LOSSLESS_FORBIDDEN_BOOL_ENV_KEYS: tuple[str, ...] = (
    "XENGINE_ASCEND_KV_FP8",
    "XENGINE_ASCEND_KV_C8_QUANT",
    "XENGINE_ASCEND_KV_TURBOQUANT_4BIT",
    "XENGINE_KV_TURBOQUANT_4BIT",
    "XENGINE_SM120_NVFP4_ATTENTION_ENABLED",
    "FLASHINFER_NVFP4_ATTN_ENABLED",
)
_LOSSLESS_ALLOWED_KV_CACHE_DTYPES: frozenset[str] = frozenset(
    {"", "auto", "bf16", "bfloat16", "fp16", "float16"}
)


def _is_worker_truthy_env_flag(raw_value: str) -> bool:
    """Match worker `_parse_flag` semantics (`val.strip().lower() not in ('', '0', 'false', 'no', 'off')`)."""
    return raw_value.strip().lower() not in _FALSY_OR_UNSET_ENV_VALUES


def _enforce_lossless_and_target_env_invariants(
    env_map: Mapping[str, str],
    *,
    profile: EvolutionProfile,
    profile_track: str,
    policy_file: Path | None,
) -> None:
    if profile.target.policy_schema == "Ascend910CPolicy":
        for shared_key in (
            "XENGINE_ASCEND_MEGA_SHARED_FUSION",
            "XENGINE_ASCEND_MEGAMOE_SHARED_FUSION",
        ):
            if _is_worker_truthy_env_flag(env_map.get(shared_key, "")):
                raise ValueError(
                    f"[Evolith-Policy-910C-01] Raw override `{shared_key}={env_map[shared_key]!r}` "
                    f"({policy_file}) is forbidden on Ascend 910C profile {profile.name!r} | "
                    "aclnnMegaMoe silently zeroes fused shared-expert outputs on arch22 | "
                    f"Fix: keep `{shared_key}=0` on Ascend 910C."
                )
    if profile_track != "lossless":
        return
    for lossy_key in _LOSSLESS_FORBIDDEN_BOOL_ENV_KEYS:
        raw_val = env_map.get(lossy_key, "").strip()
        if _is_worker_truthy_env_flag(raw_val):
            raise ValueError(
                f"[Evolith-Precision-01] Lossy environment knob `{lossy_key}={raw_val!r}` "
                f"({policy_file}) is forbidden under lossless profile {profile.name!r} | "
                "raw policy overrides must not bypass lossless KV/attention precision gates | "
                "Fix: use an explicit `precision_track='calibrated_lossy'` profile with quality gates."
            )
    kv_dtype = env_map.get("XENGINE_KV_CACHE_DTYPE", "").strip().lower()
    if kv_dtype not in _LOSSLESS_ALLOWED_KV_CACHE_DTYPES:
        raise ValueError(
            f"[Evolith-Precision-01] Lossy `XENGINE_KV_CACHE_DTYPE={kv_dtype!r}` ({policy_file}) "
            f"is forbidden under lossless profile {profile.name!r} | "
            "quantized KV cache dtypes require calibrated_lossy drift verification | "
            "Fix: use `auto`/`bf16` on lossless profiles or switch to a `calibrated_lossy` profile."
        )
    kv_codec = env_map.get("XENGINE_KV_DRAM_CODEC", "").strip().lower()
    if any(tok in kv_codec for tok in ("fp8", "int8", "c8", "4bit", "lossy")):
        raise ValueError(
            f"[Evolith-Precision-01] Lossy `XENGINE_KV_DRAM_CODEC={kv_codec!r}` ({policy_file}) "
            f"is forbidden under lossless profile {profile.name!r} | "
            "lossy KV codecs require calibrated_lossy drift verification | "
            "Fix: use a lossless codec or switch to a `calibrated_lossy` profile."
        )


def export_profile_for_nebula(
    profile_path: Path,
    *,
    image: str,
    model_uid: str,
    model_dir: str,
    output_dir: Path,
    policy_override_path: Path | None = None,
    world_size: int | None = None,
    replicas: int = 1,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Export an approved Evolith profile to a Nebula-ready deployment bundle."""
    profile: EvolutionProfile = load_profile(profile_path)
    root = repo_root or profile_path.resolve().parent.parent
    profile_track = str(profile.raw.get("precision_track", "lossless")).strip().lower()
    if not profile.target.supports_precision_track(profile_track):
        raise ValueError(
            f"Profile {profile.name!r} requests unsupported precision_track={profile_track!r} "
            f"for target {profile.target}"
        )

    env_map: dict[str, str] = {
        "XENGINE_BACKEND": _BACKEND_BY_DOCKER.get(profile.docker_backend, "cuda"),
    }
    if profile.docker_backend == "dcu":
        env_map["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    policy_num_spec_tokens: int | None = None
    policy_max_spec_batch_size: int | None = None
    policy_max_prefill_chunk: int | None = None
    policy_spec_high_batch_threshold: int | None = None
    policy_spec_high_batch_tokens: int | None = None
    dcu_policy: DcuBW1000Policy | None = None

    policy_file: Path | None = policy_override_path
    if policy_file is None and profile.approved_policy_path:
        candidate = Path(profile.approved_policy_path)
        policy_file = candidate if candidate.is_absolute() else (root / candidate)

    if policy_file is not None and policy_file.is_file():
        raw_policy = json.loads(policy_file.read_text(encoding="utf-8"))
        if not isinstance(raw_policy, dict):
            raise ValueError(f"Policy file {policy_file} must contain a JSON object")
        if profile.docker_backend == "sail":
            policy = SailPolicy.model_validate(raw_policy)
            for key, val in policy.to_worker_policy_dict().items():
                env_map[f"XENGINE_SAIL_{key.upper()}"] = str(val)
        elif (
            profile.docker_backend == "ascend"
            and raw_policy
            and all(not _RAW_ENV_KEY_RE.match(k) for k in raw_policy)
        ):
            if profile.target.policy_schema == "Ascend950PRPolicy":
                ascend_950_policy = Ascend950PRPolicy.model_validate(raw_policy)
                if (
                    profile_track == "lossless"
                    and ascend_950_policy.precision_track == "calibrated_lossy"
                ):
                    raise ValueError(
                        f"Lossy Ascend950PRPolicy ({policy_file}) cannot be exported under "
                        f"lossless profile {profile.name!r}"
                    )
                env_map.update(ascend_950_policy.to_worker_env_dict())
                policy_num_spec_tokens = ascend_950_policy.num_speculative_tokens
                policy_max_spec_batch_size = ascend_950_policy.max_spec_batch_size
                policy_max_prefill_chunk = ascend_950_policy.max_prefill_chunk
                policy_spec_high_batch_threshold = ascend_950_policy.spec_high_batch_threshold
                policy_spec_high_batch_tokens = ascend_950_policy.spec_high_batch_tokens
            else:
                ascend_policy = Ascend910CPolicy.model_validate(raw_policy)
                if (
                    profile_track == "lossless"
                    and ascend_policy.precision_track == "calibrated_lossy"
                ):
                    raise ValueError(
                        f"Lossy Ascend910CPolicy ({policy_file}) cannot be exported under "
                        f"lossless profile {profile.name!r}"
                    )
                env_map.update(ascend_policy.to_worker_env_dict())
        elif (
            profile.docker_backend == "dcu"
            and raw_policy
            and all(not _RAW_ENV_KEY_RE.match(k) for k in raw_policy)
        ):
            dcu_policy = DcuBW1000Policy(**raw_policy)
            if profile.model_family.name != "qwen4_moe":
                if dcu_policy.enable_prefix_caching:
                    raise ValueError(
                        f"DcuBW1000Policy enable_prefix_caching=True is unsupported for "
                        f"model_family={profile.model_family.name!r} on DCU (only qwen4_moe is verified)"
                    )
                if dcu_policy.spec_method != "none":
                    raise ValueError(
                        f"DcuBW1000Policy spec_method={dcu_policy.spec_method!r} is unsupported for "
                        f"model_family={profile.model_family.name!r} on DCU (only qwen4_moe is verified)"
                    )
            env_map.update(dcu_policy.to_env())
            policy_max_prefill_chunk = dcu_policy.max_prefill_chunk
            policy_num_spec_tokens = dcu_policy.num_spec_tokens
            policy_max_spec_batch_size = dcu_policy.max_spec_batch_size
        elif (
            profile.docker_backend == "sm120"
            and raw_policy
            and all(not _RAW_ENV_KEY_RE.match(k) for k in raw_policy)
        ):
            sm120_policy = Sm120Policy.model_validate(raw_policy)
            if profile_track == "lossless" and sm120_policy.precision_track == "calibrated_lossy":
                raise ValueError(
                    f"Lossy Sm120Policy ({policy_file}) cannot be exported under "
                    f"lossless profile {profile.name!r}"
                )
            env_map.update(sm120_policy.to_worker_env_dict())
        else:
            for key, val in raw_policy.items():
                if not _RAW_ENV_KEY_RE.match(key):
                    raise ValueError(
                        f"Unknown or malformed policy override key {key!r} in {policy_file}"
                    )
                env_map[key] = str(val)
            if "XENGINE_NUM_SPEC_TOKENS" in env_map:
                parsed_spec = int(env_map["XENGINE_NUM_SPEC_TOKENS"])
                if not 0 <= parsed_spec <= 7:
                    raise ValueError(f"XENGINE_NUM_SPEC_TOKENS must be in 0..=7, got {parsed_spec}")
                policy_num_spec_tokens = parsed_spec
            if "XENGINE_MAX_SPEC_BATCH_SIZE" in env_map:
                parsed_batch = int(env_map["XENGINE_MAX_SPEC_BATCH_SIZE"])
                if parsed_batch < 0:
                    raise ValueError(f"XENGINE_MAX_SPEC_BATCH_SIZE must be >= 0, got {parsed_batch}")
                policy_max_spec_batch_size = parsed_batch
            if "XENGINE_MAX_PREFILL_CHUNK" in env_map:
                parsed_chunk = int(env_map["XENGINE_MAX_PREFILL_CHUNK"])
                if parsed_chunk <= 0:
                    raise ValueError(f"XENGINE_MAX_PREFILL_CHUNK must be > 0, got {parsed_chunk}")
                policy_max_prefill_chunk = parsed_chunk
            if "XENGINE_SPEC_HIGH_BATCH_THRESHOLD" in env_map:
                parsed_thr = int(env_map["XENGINE_SPEC_HIGH_BATCH_THRESHOLD"])
                if parsed_thr < 0:
                    raise ValueError(
                        f"XENGINE_SPEC_HIGH_BATCH_THRESHOLD must be >= 0, got {parsed_thr}"
                    )
                policy_spec_high_batch_threshold = parsed_thr
            if "XENGINE_SPEC_HIGH_BATCH_TOKENS" in env_map:
                parsed_hbt = int(env_map["XENGINE_SPEC_HIGH_BATCH_TOKENS"])
                if not 0 <= parsed_hbt <= 7:
                    raise ValueError(
                        f"XENGINE_SPEC_HIGH_BATCH_TOKENS must be in 0..=7, got {parsed_hbt}"
                    )
                policy_spec_high_batch_tokens = parsed_hbt

    _enforce_lossless_and_target_env_invariants(
        env_map,
        profile=profile,
        profile_track=profile_track,
        policy_file=policy_file,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    policy_env_path = output_dir / "policy.env"
    policy_env_path.write_text(
        "\n".join(f"{k}={v}" for k, v in sorted(env_map.items())) + "\n",
        encoding="utf-8",
    )

    if world_size is not None:
        tp = world_size
    elif dcu_policy is not None:
        tp = dcu_policy.world_size
    else:
        tp = profile.hardware.default_world_size

    effective_replicas = (
        dcu_policy.replicas if (dcu_policy is not None and replicas == 1) else replicas
    )
    if dcu_policy is not None:
        apc_flag = (
            "--enable-prefix-caching"
            if dcu_policy.enable_prefix_caching
            else "--no-enable-prefix-caching"
        )
    else:
        apc_flag = (
            "--no-enable-prefix-caching"
            if profile.docker_backend == "dcu"
            else "--enable-prefix-caching"
        )
    extra_args = [
        "--world-size",
        str(tp),
        "--page-block-tokens",
        str(profile.model_family.page_block_tokens),
        apc_flag,
    ]
    if policy_max_prefill_chunk is not None and policy_max_prefill_chunk > 0:
        extra_args.extend(["--max-prefill-chunk", str(policy_max_prefill_chunk)])

    effective_spec_method = (
        dcu_policy.spec_method if dcu_policy is not None else profile.nebula_speculative_method
    )
    if env_map.get("XENGINE_SPEC_METHOD", "").strip().lower() == "none":
        effective_spec_method = "none"
    effective_num_spec_tokens = (
        policy_num_spec_tokens
        if policy_num_spec_tokens is not None
        else profile.nebula_num_spec_tokens
    )
    if effective_spec_method != "none" and effective_num_spec_tokens > 0:
        extra_args.extend(
            [
                "--speculative-method",
                effective_spec_method,
                "--num-speculative-tokens",
                str(effective_num_spec_tokens),
            ]
        )
        if policy_max_spec_batch_size is not None and policy_max_spec_batch_size > 0:
            extra_args.extend(["--max-spec-batch-size", str(policy_max_spec_batch_size)])
        if (
            policy_spec_high_batch_threshold is not None
            and policy_spec_high_batch_tokens is not None
            and policy_spec_high_batch_threshold > 0
            and policy_spec_high_batch_tokens > 0
        ):
            extra_args.extend(
                [
                    "--spec-high-batch-threshold",
                    str(policy_spec_high_batch_threshold),
                    "--spec-high-batch-tokens",
                    str(policy_spec_high_batch_tokens),
                ]
            )

    deployment = {
        "profile": profile.name,
        "model_uid": model_uid,
        "model_name": model_dir,
        "engine_type": profile.nebula_engine_type,
        "hardware": profile.hardware.name,
        "model_family": profile.model_family.name,
        "precision_track": profile_track,
        "docker_image": image,
        "dockerfile": profile.docker_dockerfile,
        "replicas": effective_replicas,
        "extra_args": extra_args,
        "env": env_map,
    }
    if dcu_policy is not None:
        deployment["topology"] = dcu_policy.topology
        deployment["world_size"] = tp
    manifest_path = output_dir / "nebula-deployment.json"
    manifest_path.write_text(json.dumps(deployment, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "exported",
        "profile": profile.name,
        "policy_env": str(policy_env_path),
        "nebula_deployment": str(manifest_path),
        "docker_image": image,
    }

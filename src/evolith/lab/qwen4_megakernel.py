"""Measured, budgeted single-GPU SM120 megakernel evolution for Qwen4-35B-A3B (NVFP4).

Strictly follows Evolith's governing principles (AGENTS.md):
- Observes real CUDA kernel operator-family costs on the target workload before choosing
  optimization targets; never hardcodes a permanent hotspot.
- Explicitly records unsupported bottlenecks (`gdn_recurrence_conv`,
  `qsa_sparse_attn_indexer`, `lm_head_projection`, `greedy_argmax`) as `capability_gaps`.
- Gates every persistent megakernel candidate through trusted compositional task-permission
  verification (`evolith.lab.megaverify`) before any GPU execution.
- Requires both DRAM-cold isolated microbenchmark confirmation (`seed=31`, then fresh
  `seed=73`) AND `>= 5` alternating AB/BA full-model 64-token CUDA-Graph decode trials
  against the **current approved incumbent** using unchanged `decide()` (`99%` one-sided
  paired bootstrap lower bound `> 1.03`, `CV <= 0.10`) plus exact deterministic greedy
  64-token agreement and observed megakernel dispatch counters.
- Preserves all accepted and rejected trials in atomic JSON reports and append-only
  `RunStore`; never modifies persistent services or source checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from evolith.lab.contracts import StrictModel, content_hash
from evolith.lab.measurement import decide
from evolith.lab.megaverify import (
    VerificationReport,
    verify_sm120_gated_outproj_decomposition,
    verify_sm120_hc_2bar_decomposition,
    verify_sm120_hc_fused_decomposition,
    verify_sm120_qwen4_megamoe_asymmetric_decomposition,
    verify_sm120_qwen4_megamoe_decomposition,
)
from evolith.lab.store import RunStore, new_run_id, write_json

SUPPORTED_QWEN4_FAMILIES: frozenset[str] = frozenset(
    {
        "moe_sublayer",
        "hyperconnection",
        "gdn_wide_inproj",
        "attn_gated_outproj",
        "qsa_index_proj",
    }
)

DEFAULT_QWEN4_CONTAINER_IMAGE: str = "harbor.cloud.com/sglang/sglang:v0.5.23"


class Qwen4MegakernelPolicy(StrictModel):
    """Bounded, typed single-GPU SM120 megakernel policy for Qwen4-35B-A3B."""

    version: Literal[1] = 1
    moe_backend: Literal[
        "stock_cutlass",
        "sm120_megamoe_persistent",
        "sm120_megamoe_asymmetric",
        "sm120_megamoe_packed",
    ] = "stock_cutlass"
    hc_backend: Literal[
        "stock_3kernel",
        "sm120_hc_fused_persistent",
        "sm120_hc_2bar_persistent",
        "sm120_hc_2bar_shared_mix",
    ] = "stock_3kernel"
    wide_gemv_backend: Literal[
        "stock_cublas",
        "sm120_gemv_r1",
        "sm120_gemv_r2",
        "sm120_gemv_cg",
        "sm120_gemv_cg_gdn",
        "sm120_gemv_cg_qsa",
        "sm120_gemv_mlp8",
    ] = "stock_cublas"
    gated_outproj_backend: Literal[
        "stock_separate",
        "sm120_gated_outproj_v2",
        "sm120_gated_outproj_early4",
    ] = "stock_separate"
    qsa_index_backend: Literal[
        "stock_cublas",
        "sm120_qsa_index_gemv",
    ] = "stock_cublas"

    @property
    def key(self) -> str:
        return (
            f"moe:{self.moe_backend}|hc:{self.hc_backend}|"
            f"gemv:{self.wide_gemv_backend}|outp:{self.gated_outproj_backend}|"
            f"qidx:{self.qsa_index_backend}"
        )


class Qwen4MegakernelConfig(StrictModel):
    remote: str = Field(pattern=r"^[A-Za-z0-9._-]+(@[A-Za-z0-9._-]+)?$")
    port: int = Field(default=22, ge=1, le=65535)
    remote_root: Path = Path("/tmp/evolith-qwen4-sm120")
    model_dir: Path = Path("/mnt/share_hdd_01/Qwen4-35B-A3B")
    output: Path = Path("results")
    container_image: str = Field(
        default=DEFAULT_QWEN4_CONTAINER_IMAGE, min_length=3, max_length=512
    )
    control_path: Path | None = None
    initial_policy_path: Path | None = None
    parent_run: str | None = Field(default=None, min_length=3, max_length=128)
    gpu: int = Field(default=0, ge=0, le=7)
    prompt: str = Field(
        default=(
            "Write a Python function binary_search(arr, target) that returns the index "
            "of target in a sorted list, or -1 if absent:\n\ndef binary_search(arr, target):"
        ),
        min_length=1,
        max_length=512,
    )
    decode_tokens: Literal[64] = 64
    observe_tokens: int = Field(default=24, ge=8, le=64)
    cycles: int = Field(default=2, ge=1, le=8)
    evaluations: int = Field(default=12, ge=2, le=64)
    model_evaluations: int = Field(default=3, ge=1, le=8)
    families_per_cycle: int = Field(default=4, ge=1, le=5)
    rounds: int = Field(default=19, ge=5, le=101)
    iterations: int = Field(default=30, ge=1, le=500)
    model_pairs: int = Field(default=5, ge=5, le=19)
    min_share: float = Field(default=0.03, gt=0.0, lt=1.0)
    seconds: int = Field(default=3600, ge=60, le=7200)


def verify_policy_megakernels(policy: Qwen4MegakernelPolicy) -> dict[str, VerificationReport]:
    """Run trusted compositional task-permission checks for enabled persistent megakernels."""
    reports: dict[str, VerificationReport] = {}
    if policy.moe_backend == "sm120_megamoe_persistent":
        reports["sm120_qwen4_megamoe_kernel"] = verify_sm120_qwen4_megamoe_decomposition()
    elif policy.moe_backend in ("sm120_megamoe_asymmetric", "sm120_megamoe_packed"):
        reports["sm120_qwen4_megamoe_asymmetric_kernel"] = (
            verify_sm120_qwen4_megamoe_asymmetric_decomposition()
        )
    if policy.hc_backend == "sm120_hc_fused_persistent":
        reports["sm120_hc_combine_norm_mix_kernel"] = verify_sm120_hc_fused_decomposition()
    elif policy.hc_backend in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
        # Earlier reads of immutable weights leave task permissions and barriers unchanged.
        reports["sm120_hc_2bar_kernel"] = verify_sm120_hc_2bar_decomposition()
    if policy.gated_outproj_backend != "stock_separate":
        reports["sm120_gated_outproj_k4096_kernel"] = verify_sm120_gated_outproj_decomposition()
    return reports


def ordered_qwen4_targets(families: list[dict], *, min_share: float = 0.03) -> list[dict]:
    """Select supported operator families ordered strictly by measured GPU cost."""
    eligible = [
        fam
        for fam in families
        if fam.get("supported") is True
        and fam.get("name") in SUPPORTED_QWEN4_FAMILIES
        and float(fam.get("total_us", 0.0)) > 0.0
        and float(fam.get("share", 0.0)) >= min_share
    ]
    return sorted(eligible, key=lambda fam: (-float(fam["total_us"]), str(fam["name"])))


def qwen4_family_candidates(
    incumbent: Qwen4MegakernelPolicy, family: str
) -> list[Qwen4MegakernelPolicy]:
    """Bounded single-family mutations around `incumbent`; never returns `incumbent`."""
    candidates: list[Qwen4MegakernelPolicy] = []
    if family == "moe_sublayer":
        if incumbent.moe_backend == "sm120_megamoe_asymmetric":
            candidates.append(incumbent.model_copy(update={"moe_backend": "sm120_megamoe_packed"}))
        for bk in (
            "sm120_megamoe_asymmetric",
            "sm120_megamoe_persistent",
            "stock_cutlass",
        ):
            if bk != incumbent.moe_backend:
                candidates.append(incumbent.model_copy(update={"moe_backend": bk}))
    elif family == "hyperconnection":
        if incumbent.hc_backend == "sm120_hc_2bar_persistent":
            candidates.append(
                incumbent.model_copy(update={"hc_backend": "sm120_hc_2bar_shared_mix"})
            )
        for bk in (
            "sm120_hc_2bar_persistent",
            "sm120_hc_fused_persistent",
            "stock_3kernel",
        ):
            if bk != incumbent.hc_backend:
                candidates.append(incumbent.model_copy(update={"hc_backend": bk}))
    elif family == "gdn_wide_inproj":
        # The GDN component cannot qualify the QSA hook. Keep the joint CG
        # policy replayable, but only propose CG for the measured projection.
        for bk in (
            "sm120_gemv_cg_gdn",
            "sm120_gemv_mlp8",
            "sm120_gemv_r1",
            "sm120_gemv_r2",
            "stock_cublas",
        ):
            if bk != incumbent.wide_gemv_backend:
                candidates.append(incumbent.model_copy(update={"wide_gemv_backend": bk}))
    elif family == "attn_gated_outproj":
        if incumbent.gated_outproj_backend == "sm120_gated_outproj_v2":
            candidates.append(
                incumbent.model_copy(update={"gated_outproj_backend": "sm120_gated_outproj_early4"})
            )
        for bk in ("sm120_gated_outproj_v2", "stock_separate"):
            if bk != incumbent.gated_outproj_backend:
                candidates.append(incumbent.model_copy(update={"gated_outproj_backend": bk}))
    elif family == "qsa_index_proj":
        for bk in ("sm120_qsa_index_gemv", "stock_cublas"):
            if bk != incumbent.qsa_index_backend:
                candidates.append(incumbent.model_copy(update={"qsa_index_backend": bk}))
    else:
        raise ValueError(f"Unsupported Qwen4 operator family: {family!r}")

    deduped: list[Qwen4MegakernelPolicy] = []
    seen = {incumbent.key}
    for cand in candidates:
        if cand.key not in seen:
            seen.add(cand.key)
            deduped.append(cand)
    return deduped


def compose_qwen4_proposals(
    incumbent: Qwen4MegakernelPolicy, winners: list[dict]
) -> list[Qwen4MegakernelPolicy]:
    """Compose confirmed micro-winners ordered by descending predicted latency savings,
    followed by narrower single-family fallbacks if the combined proposal fails."""
    ordered = sorted(winners, key=lambda item: -float(item["predicted_saving_us"]))
    out: list[Qwen4MegakernelPolicy] = []
    seen = {incumbent.key}

    def _apply_one(updates: dict[str, str], item: dict) -> None:
        fam = item["family"]
        pol = Qwen4MegakernelPolicy.model_validate(item["policy"])
        if fam == "moe_sublayer":
            updates["moe_backend"] = pol.moe_backend
        elif fam == "hyperconnection":
            updates["hc_backend"] = pol.hc_backend
        elif fam == "gdn_wide_inproj":
            updates["wide_gemv_backend"] = pol.wide_gemv_backend
        elif fam == "attn_gated_outproj":
            updates["gated_outproj_backend"] = pol.gated_outproj_backend
        elif fam == "qsa_index_proj":
            updates["qsa_index_backend"] = pol.qsa_index_backend

    best_per_family: list[dict] = []
    seen_families: set[str] = set()
    for item in ordered:
        if item["family"] not in seen_families:
            seen_families.add(item["family"])
            best_per_family.append(item)

    for count in range(len(best_per_family), 0, -1):
        updates: dict[str, str] = {}
        for item in best_per_family[:count]:
            _apply_one(updates, item)
        composed = incumbent.model_copy(update=updates)
        if composed.key not in seen:
            seen.add(composed.key)
            out.append(composed)

    for item in ordered:
        updates = {}
        _apply_one(updates, item)
        single = incumbent.model_copy(update=updates)
        if single.key not in seen:
            seen.add(single.key)
            out.append(single)
    return out


_MICRO_BOUNDS: dict[str, dict[str, float]] = {
    "moe_sublayer": {
        "max_abs_vs_incumbent": 0.05,
        "rel_l2_vs_incumbent": 0.02,
        "min_cos_vs_incumbent": 0.9995,
        "max_abs_vs_fp64": 0.75,
        "rel_l2_vs_fp64": 0.25,
        "min_norm_ratio_vs_fp64": 0.85,
        "max_norm_ratio_vs_fp64": 1.15,
        "min_cos_vs_fp64": 0.985,
    },
    "default_bf16": {
        "max_abs_vs_incumbent": 0.05,
        "rel_l2_vs_incumbent": 0.02,
        "min_cos_vs_incumbent": 0.9995,
        "max_abs_vs_fp64": 0.05,
        "rel_l2_vs_fp64": 0.02,
        "min_norm_ratio_vs_fp64": 0.98,
        "max_norm_ratio_vs_fp64": 1.02,
        "min_cos_vs_fp64": 0.9995,
    },
}

_POLICY_DISPATCH_SPECS: tuple[tuple[str, str, str], ...] = (
    ("moe_backend", "stock_cutlass", "megamoe"),
    ("hc_backend", "stock_3kernel", "hc_fused"),
    ("wide_gemv_backend", "stock_cublas", "wide_gemv"),
    ("gated_outproj_backend", "stock_separate", "gated_outproj"),
    ("qsa_index_backend", "stock_cublas", "qsa_index"),
)


def _finite_float(mapping: dict, key: str) -> float | None:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _strict_int(mapping: dict, key: str) -> int | None:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def evaluate_micro_correctness(raw: dict, family: str) -> tuple[bool, list[str]]:
    """Independently verify component accuracy, magnitude preservation, and FP64 bounds."""
    reasons: list[str] = []
    if not isinstance(raw, dict):
        return False, ["Microbenchmark payload is not a dict."]
    if raw.get("immutable_preserved") is not True:
        reasons.append("Microbenchmark input immutability check failed or missing.")
    if raw.get("finite") is not True:
        reasons.append("Microbenchmark output finiteness check failed or missing.")
    if raw.get("correct") is not True:
        reasons.append("Worker reported microbenchmark correctness failure.")

    bounds = _MICRO_BOUNDS.get(family, _MICRO_BOUNDS["default_bf16"])
    max_abs_inc = _finite_float(raw, "max_abs_vs_incumbent")
    rel_l2_inc = _finite_float(raw, "rel_l2_vs_incumbent")
    cos_inc = _finite_float(raw, "cos_vs_incumbent")
    max_abs_ref = _finite_float(raw, "max_abs_vs_fp64")
    rel_l2_ref = _finite_float(raw, "rel_l2_vs_fp64")
    norm_ratio_ref = _finite_float(raw, "norm_ratio_vs_fp64")
    cos_ref = _finite_float(raw, "cos_vs_fp64")

    if max_abs_inc is None or max_abs_inc > bounds["max_abs_vs_incumbent"]:
        reasons.append(
            f"max_abs_vs_incumbent={max_abs_inc} exceeds {bounds['max_abs_vs_incumbent']}"
        )
    if rel_l2_inc is None or rel_l2_inc > bounds["rel_l2_vs_incumbent"]:
        reasons.append(f"rel_l2_vs_incumbent={rel_l2_inc} exceeds {bounds['rel_l2_vs_incumbent']}")
    if cos_inc is None or cos_inc < bounds["min_cos_vs_incumbent"]:
        reasons.append(f"cos_vs_incumbent={cos_inc} below {bounds['min_cos_vs_incumbent']}")
    if max_abs_ref is None or max_abs_ref > bounds["max_abs_vs_fp64"]:
        reasons.append(f"max_abs_vs_fp64={max_abs_ref} exceeds {bounds['max_abs_vs_fp64']}")
    if rel_l2_ref is None or rel_l2_ref > bounds["rel_l2_vs_fp64"]:
        reasons.append(f"rel_l2_vs_fp64={rel_l2_ref} exceeds {bounds['rel_l2_vs_fp64']}")
    if (
        norm_ratio_ref is None
        or norm_ratio_ref < bounds["min_norm_ratio_vs_fp64"]
        or norm_ratio_ref > bounds["max_norm_ratio_vs_fp64"]
    ):
        reasons.append(
            f"norm_ratio_vs_fp64={norm_ratio_ref} outside "
            f"[{bounds['min_norm_ratio_vs_fp64']}, {bounds['max_norm_ratio_vs_fp64']}]"
        )
    if cos_ref is None or cos_ref < bounds["min_cos_vs_fp64"]:
        reasons.append(f"cos_vs_fp64={cos_ref} below {bounds['min_cos_vs_fp64']}")

    return len(reasons) == 0, reasons


def evaluate_micro_result(raw: dict, family: str, *, seed: int) -> dict:
    """Trusted controller evaluation of a component microbenchmark trial."""
    correct_ok, corr_reasons = evaluate_micro_correctness(raw, family)
    timing = decide(
        raw["incumbent_us"],
        raw["candidate_us"],
        min_gain=0.03,
        max_cv=0.10,
        seed=seed,
    )
    return raw | {
        "correct": correct_ok,
        "correctness_reasons": corr_reasons,
        "timing": timing.model_dump(),
    }


def verify_policy_dispatch_counters(
    policy: Qwen4MegakernelPolicy,
    counters: object,
    *,
    label: str,
    expected_arm: int | None = None,
    min_decode_steps: int = 1,
) -> tuple[bool, list[str]]:
    """Verify hardware dispatch counters for one arm of a full-model run (both active and stock)."""
    if not isinstance(counters, dict):
        return False, [f"{label}: missing dispatch counter dictionary."]
    reasons: list[str] = []
    if expected_arm is not None:
        arm_val = _strict_int(counters, "arm")
        if arm_val != expected_arm:
            reasons.append(
                f"{label}: expected arm={expected_arm}, observed arm={counters.get('arm')!r}."
            )
    for field_name, stock_backend, counter_key in _POLICY_DISPATCH_SPECS:
        backend = getattr(policy, field_name)
        if backend != stock_backend:
            cnt = _strict_int(counters, counter_key)
            if cnt is None or cnt < min_decode_steps:
                reasons.append(
                    f"{label}: {field_name}={backend} requires {counter_key} >= {min_decode_steps}, "
                    f"observed {counters.get(counter_key)!r}."
                )
        elif counter_key in counters:
            cnt = _strict_int(counters, counter_key)
            if cnt != 0:
                reasons.append(
                    f"{label}: stock {field_name}={backend} requires {counter_key} == 0, "
                    f"observed {counters.get(counter_key)!r}."
                )
    # A combined counter cannot prove that the other projection stayed stock.
    if policy.wide_gemv_backend in ("sm120_gemv_cg_gdn", "sm120_gemv_cg_qsa"):
        gdn = _strict_int(counters, "gdn_inproj")
        qkv = _strict_int(counters, "qsa_qkv")
        active, inactive = (gdn, qkv) if policy.wide_gemv_backend.endswith("_gdn") else (qkv, gdn)
        if active is None or active < min_decode_steps or inactive != 0:
            reasons.append(f"{label}: unexpected split dispatch gdn_inproj={gdn}, qsa_qkv={qkv}")
        if active != _strict_int(counters, "wide_gemv"):
            reasons.append(f"{label}: split counter disagrees with wide_gemv")
    return len(reasons) == 0, reasons


def evaluate_full_model_abba(
    raw: dict,
    incumbent: Qwen4MegakernelPolicy,
    candidate: Qwen4MegakernelPolicy,
    *,
    model_pairs: int,
    decode_tokens: int,
) -> dict:
    """Trusted controller gate verifying timing, 64-token greedy parity, and EVERY pair's
    incumbent + candidate hardware dispatch counters."""
    inc_us = raw.get("incumbent_decode_us")
    cnd_us = raw.get("candidate_decode_us")
    pairs = raw.get("pairs")

    reasons: list[str] = []
    counts_valid = (
        isinstance(inc_us, list)
        and isinstance(cnd_us, list)
        and isinstance(pairs, list)
        and len(inc_us) == model_pairs
        and len(cnd_us) == model_pairs
        and len(pairs) == model_pairs
        and model_pairs > 0
    )
    if not counts_valid:
        raise ValueError(
            f"Full-model AB/BA requires exactly {model_pairs} pairs and timing samples; "
            f"got inc_us={len(inc_us) if isinstance(inc_us, list) else None}, "
            f"cnd_us={len(cnd_us) if isinstance(cnd_us, list) else None}, "
            f"pairs={len(pairs) if isinstance(pairs, list) else None}."
        )
    assert isinstance(inc_us, list) and isinstance(cnd_us, list) and isinstance(pairs, list)

    timing = decide(
        inc_us,
        cnd_us,
        min_gain=0.03,
        max_cv=0.10,
        seed=0,
    )
    reasons.extend(timing.reasons)

    first_inc_ids = pairs[0].get("incumbent_token_ids") if isinstance(pairs[0], dict) else None
    valid_baseline_tokens = (
        isinstance(first_inc_ids, list)
        and len(first_inc_ids) == decode_tokens
        and all(isinstance(tok, int) and not isinstance(tok, bool) for tok in first_inc_ids)
    )
    tokens_identical = (
        bool(raw.get("tokens_identical"))
        and valid_baseline_tokens
        and all(
            isinstance(p, dict)
            and p.get("incumbent_token_ids") == first_inc_ids
            and p.get("candidate_token_ids") == first_inc_ids
            for p in pairs
        )
    )
    if not tokens_identical:
        reasons.append("Generated 64-token greedy outputs differed from incumbent.")

    min_steps = max(1, decode_tokens - 1)
    dispatch_reasons: list[str] = []
    for idx, pair_entry in enumerate(pairs):
        if not isinstance(pair_entry, dict):
            dispatch_reasons.append(f"pair[{idx}]: entry is not a dict.")
            continue
        inc_ok, inc_r = verify_policy_dispatch_counters(
            incumbent,
            pair_entry.get("incumbent_counters"),
            label=f"pair[{idx}].incumbent",
            expected_arm=0,
            min_decode_steps=min_steps,
        )
        cnd_ok, cnd_r = verify_policy_dispatch_counters(
            candidate,
            pair_entry.get("candidate_counters"),
            label=f"pair[{idx}].candidate",
            expected_arm=1,
            min_decode_steps=min_steps,
        )
        if not inc_ok:
            dispatch_reasons.extend(inc_r)
        if not cnd_ok:
            dispatch_reasons.extend(cnd_r)

    summary_cnd = raw.get("candidate_dispatch_counts")
    sum_ok, sum_r = verify_policy_dispatch_counters(
        candidate,
        summary_cnd,
        label="summary.candidate",
        expected_arm=1,
        min_decode_steps=min_steps,
    )
    if not sum_ok:
        dispatch_reasons.extend(sum_r)
    elif isinstance(pairs[-1], dict) and summary_cnd != pairs[-1].get("candidate_counters"):
        dispatch_reasons.append(
            "summary.candidate: candidate_dispatch_counts does not match final pair candidate_counters."
        )

    dispatched = len(dispatch_reasons) == 0
    if not dispatched:
        reasons.extend(dispatch_reasons)

    approved = timing.accepted and tokens_identical and dispatched
    return raw | {
        "timing": timing.model_dump(),
        "tokens_identical": tokens_identical,
        "dispatched": dispatched,
        "approved": approved,
        "reasons": reasons,
    }


class Qwen4MegakernelEvolution:
    """Trusted measurement-first single-GPU SM120 megakernel evolution controller."""

    def __init__(self, config: Qwen4MegakernelConfig) -> None:
        self.config = config
        self.started = time.monotonic()
        self.run_id = new_run_id()
        self.directory = config.output.resolve() / self.run_id
        self.store = RunStore(config.output / "runs.sqlite3")
        self.worker_path = Path(__file__).with_name("qwen4_megakernel_worker.py")

    def _remaining(self) -> float:
        rem = self.config.seconds - (time.monotonic() - self.started)
        if rem <= 0:
            raise TimeoutError("Qwen4MegakernelEvolution wall-time budget exhausted.")
        return rem

    def _ssh_base(self) -> list[str]:
        cmd = [
            "ssh",
            "-p",
            str(self.config.port),
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=20",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if self.config.control_path:
            cmd += ["-o", f"ControlPath={self.config.control_path}"]
        return cmd

    def _local(self, command: list[str], directory: Path, timeout: int | None = None) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        bounded = min(timeout or 900, max(1, int(self._remaining())))
        proc = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=bounded)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                stdout, stderr = proc.communicate()
            (directory / "worker.log").write_text(stdout + stderr)
            raise TimeoutError(f"Command exceeded {bounded}s; process group terminated.") from None
        (directory / "worker.log").write_text(stdout + stderr)
        if proc.returncode:
            raise RuntimeError(f"Command exited {proc.returncode}; see {directory / 'worker.log'}")
        return stdout

    def _remote(self, script: str, directory: Path, timeout: int = 900) -> str:
        last_err: RuntimeError | None = None
        for attempt in range(12):
            bounded = min(timeout, max(1, int(self._remaining())))
            wrapped = (
                f"timeout --signal=TERM --kill-after=10 {bounded + 15} "
                f"bash -lc {shlex.quote(script)}"
            )
            try:
                return self._local(
                    [*self._ssh_base(), self.config.remote, wrapped], directory, bounded
                )
            except RuntimeError as exc:
                last_err = exc
                if "Command exited 255;" not in str(exc) or attempt == 11:
                    raise
                time.sleep(10.0)
        assert last_err is not None
        raise last_err

    @staticmethod
    def _extract_json(stdout: str, marker: str = "EVOLITH_QWEN4_JSON:") -> dict:
        for line in reversed(stdout.splitlines()):
            if line.startswith(marker):
                return json.loads(line[len(marker) :].strip())
        raise ValueError(f"Missing {marker} payload in remote worker output.")

    def _worker_artifact_paths(self) -> tuple[Path, ...]:
        worker_path = self.worker_path.resolve()
        worker_dir = worker_path.parent
        paths = (
            worker_path,
            worker_dir / "_qwen4_megakernel_cmds.py",
            worker_dir / "qwen4_megakernel_csrc" / "kernels_part1.cuh",
            worker_dir / "qwen4_megakernel_csrc" / "kernels_part2.cuh",
        )
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"Missing worker artifact: {p}")
        return paths

    def _controller_fingerprint(self) -> str:
        from evolith.formal import megaverify as formal_megaverify

        digest = hashlib.sha256()
        for path in (
            Path(__file__).resolve(),
            *self._worker_artifact_paths(),
            Path(formal_megaverify.__file__).resolve(),
            Path(__file__).with_name("megaverify.py").resolve(),
        ):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def _docker_run_script(
        self,
        *,
        cname: str,
        remote_dir: str,
        remote_cache: str,
        worker_args: str,
        precheck_config: bool = False,
    ) -> str:
        gpu_arg = shlex.quote(f'"device={self.config.gpu}"')
        precheck = (
            f"test -f {shlex.quote(str(self.config.model_dir / 'config.json'))}\n"
            if precheck_config
            else ""
        )
        return (
            f"set -euo pipefail\n"
            f"sudo -n docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true\n"
            f"trap 'sudo -n docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true' EXIT TERM INT\n"
            f"apps=$(nvidia-smi -i {self.config.gpu} --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')\n"
            f'if [ -n "$apps" ]; then echo "Active GPU processes on device {self.config.gpu}: $apps" >&2; exit 2; fi\n'
            f"{precheck}"
            f"sudo -n docker run --rm --name {shlex.quote(cname)} "
            f"--network=none --ipc=private --shm-size=16g "
            f"--gpus {gpu_arg} "
            f"-v {shlex.quote(str(self.config.model_dir))}:/model:ro "
            f"-v {shlex.quote(remote_dir)}:/work:ro "
            f"-v {shlex.quote(remote_cache)}:/jit_cache "
            f"-v {shlex.quote(remote_cache + '/root_cache')}:/root/.cache "
            f"-e TORCH_EXTENSIONS_DIR=/jit_cache "
            f"-e EVOLITH_QWEN4_RUN_ID={shlex.quote(self.run_id)} "
            f"{shlex.quote(self.config.container_image)} "
            f"python3 /work/qwen4_megakernel_worker.py {worker_args}"
        )

    def prepare(self) -> dict:
        worker_artifacts = self._worker_artifact_paths()
        worker_dir = worker_artifacts[0].parent
        remote_dir = f"{self.config.remote_root.as_posix()}/{self.run_id}"
        remote_cache = f"{self.config.remote_root.as_posix()}/jit_cache_gpu{self.config.gpu}"
        self._remote(
            f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(remote_cache)} {shlex.quote(remote_cache + '/root_cache')}",
            self.directory / "prepare" / "mkdir",
            30,
        )
        ssh_str = " ".join(shlex.quote(part) for part in self._ssh_base())
        self._local(
            [
                "rsync",
                "-az",
                "-e",
                ssh_str,
                str(worker_artifacts[0]),
                str(worker_artifacts[1]),
                str(worker_dir / "qwen4_megakernel_csrc"),
                f"{self.config.remote}:{remote_dir}/",
            ],
            self.directory / "prepare" / "sync",
            60,
        )
        cname = f"evolith-qwen4-{self.run_id}-prep"
        prep_out = self._remote(
            self._docker_run_script(
                cname=cname,
                remote_dir=remote_dir,
                remote_cache=remote_cache,
                worker_args="prepare",
                precheck_config=True,
            ),
            self.directory / "prepare" / "compile",
            300,
        )
        env_info = self._extract_json(prep_out)
        return {
            "controller": self._controller_fingerprint(),
            "remote_dir": remote_dir,
            "remote_cache": remote_cache,
            "environment": env_info,
        }

    def observe(self, policy: Qwen4MegakernelPolicy, cycle: int, meta: dict) -> dict:
        cname = f"evolith-qwen4-{self.run_id}-obs-{cycle:02d}"
        worker_args = (
            f"observe "
            f"--policy-json {shlex.quote(policy.model_dump_json())} "
            f"--prompt {shlex.quote(self.config.prompt)} "
            f"--observe-tokens {self.config.observe_tokens}"
        )
        script = self._docker_run_script(
            cname=cname,
            remote_dir=meta["remote_dir"],
            remote_cache=meta["remote_cache"],
            worker_args=worker_args,
        )
        out = self._remote(script, self.directory / f"cycle-{cycle:02d}" / "observe", 1500)
        obs = self._extract_json(out)
        obs_ok, obs_reasons = verify_policy_dispatch_counters(
            policy,
            obs.get("dispatch_counters"),
            label=f"cycle[{cycle}].observe",
            expected_arm=0,
            min_decode_steps=max(1, self.config.observe_tokens - 1),
        )
        if not obs_ok:
            raise RuntimeError(
                f"Observation dispatch verification failed: {'; '.join(obs_reasons)}"
            )
        write_json(self.directory / f"cycle-{cycle:02d}" / "observation.json", obs)
        return obs

    def microbenchmark(
        self,
        incumbent: Qwen4MegakernelPolicy,
        candidate: Qwen4MegakernelPolicy,
        family: str,
        *,
        seed: int,
        stage_dir: Path,
        meta: dict,
    ) -> dict:
        cname = f"evolith-qwen4-{self.run_id}-mic-{stage_dir.name}"[:60]
        worker_args = (
            f"micro "
            f"--family {shlex.quote(family)} "
            f"--incumbent-json {shlex.quote(incumbent.model_dump_json())} "
            f"--candidate-json {shlex.quote(candidate.model_dump_json())} "
            f"--rounds {self.config.rounds} "
            f"--iterations {self.config.iterations} "
            f"--seed {seed}"
        )
        script = self._docker_run_script(
            cname=cname,
            remote_dir=meta["remote_dir"],
            remote_cache=meta["remote_cache"],
            worker_args=worker_args,
        )
        out = self._remote(script, stage_dir, 420)
        raw = self._extract_json(out)
        result = evaluate_micro_result(raw, family, seed=seed)
        write_json(stage_dir / "micro.json", result)
        return result

    def verify_full_model(
        self,
        incumbent: Qwen4MegakernelPolicy,
        candidate: Qwen4MegakernelPolicy,
        *,
        stage_dir: Path,
        meta: dict,
    ) -> dict:
        cname = f"evolith-qwen4-{self.run_id}-abba-{stage_dir.name}"[:60]
        worker_args = (
            f"abba "
            f"--incumbent-json {shlex.quote(incumbent.model_dump_json())} "
            f"--candidate-json {shlex.quote(candidate.model_dump_json())} "
            f"--prompt {shlex.quote(self.config.prompt)} "
            f"--decode-tokens {self.config.decode_tokens} "
            f"--pairs {self.config.model_pairs}"
        )
        script = self._docker_run_script(
            cname=cname,
            remote_dir=meta["remote_dir"],
            remote_cache=meta["remote_cache"],
            worker_args=worker_args,
        )
        out = self._remote(script, stage_dir, 1500)
        raw = self._extract_json(out)
        result = evaluate_full_model_abba(
            raw,
            incumbent,
            candidate,
            model_pairs=self.config.model_pairs,
            decode_tokens=self.config.decode_tokens,
        )
        write_json(stage_dir / "full_model_abba.json", result)
        return result

    def _load_initial_incumbent(self) -> tuple[Qwen4MegakernelPolicy, dict]:
        if self.config.initial_policy_path is None:
            inc = Qwen4MegakernelPolicy()
            return inc, {
                "step": 0,
                "policy": inc.model_dump(),
                "source": "stock_baseline",
                "parent_run": self.config.parent_run,
            }
        p_path = self.config.initial_policy_path
        if not p_path.is_file():
            raise FileNotFoundError(f"Initial policy file not found: {p_path}")
        inc = Qwen4MegakernelPolicy.model_validate_json(p_path.read_text())
        init_mv = verify_policy_megakernels(inc)
        failed = [
            f"{k}: {r}" for k, rep in init_mv.items() if not rep.verified for r in rep.reasons
        ]
        if failed:
            raise ValueError(
                f"Initial policy {p_path} failed MegaVerify check: {'; '.join(failed)}"
            )
        return inc, {
            "step": 0,
            "policy": inc.model_dump(),
            "source": "initial_policy",
            "initial_policy_path": str(p_path),
            "parent_run": self.config.parent_run,
        }

    def run(self) -> dict:
        incumbent, init_lineage_entry = self._load_initial_incumbent()
        initial_incumbent = incumbent
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = self.prepare()
        attempted_micro: set[tuple[str, str, str]] = set()
        attempted_model: set[tuple[str, str]] = set()
        evals_spent = 0
        model_evals_spent = 0
        cycles_log: list[dict] = []
        lineage: list[dict] = [init_lineage_entry]
        stop_reason = "cycle_budget_exhausted"

        for cycle in range(self.config.cycles):
            obs = self.observe(incumbent, cycle, meta)
            families = obs.get("families", [])
            capability_gaps = [fam for fam in families if not fam.get("supported", False)]
            targets = ordered_qwen4_targets(families, min_share=self.config.min_share)

            cycle_record: dict = {
                "cycle": cycle,
                "incumbent_before": incumbent.model_dump(),
                "observation": obs,
                "capability_gaps": capability_gaps,
                "selected_targets": [],
                "megaverify_checks": [],
                "micro_trials": [],
                "confirmed_winners": [],
                "model_trials": [],
                "promoted": None,
            }

            if not targets:
                stop_reason = "no_observed_supported_bottleneck"
                cycles_log.append(cycle_record)
                break

            selected = targets[: self.config.families_per_cycle]
            cycle_record["selected_targets"] = selected
            untried_found = False

            for fam_info in selected:
                fam = str(fam_info["name"])
                for cand in qwen4_family_candidates(incumbent, fam):
                    trial_key = (incumbent.key, fam, cand.key)
                    if trial_key in attempted_micro:
                        continue
                    # Reserve 2 evaluations (search + fresh-seed confirmation)
                    if evals_spent + 2 > self.config.evaluations:
                        stop_reason = "evaluation_budget_exhausted"
                        break
                    untried_found = True
                    attempted_micro.add(trial_key)

                    # Stage 0: Trusted Compositional MegaVerify Gate!
                    mv_reports = verify_policy_megakernels(cand)
                    mv_entry = {
                        "candidate": cand.key,
                        "reports": {k: v.model_dump() for k, v in mv_reports.items()},
                        "verified": all(r.verified for r in mv_reports.values()),
                    }
                    cycle_record["megaverify_checks"].append(mv_entry)
                    if not mv_entry["verified"]:
                        cycle_record["micro_trials"].append(
                            {
                                "family": fam,
                                "incumbent": incumbent.model_dump(),
                                "candidate": cand.model_dump(),
                                "stage": "megaverify_gate",
                                "accepted": False,
                                "reasons": [r for rep in mv_reports.values() for r in rep.reasons],
                            }
                        )
                        continue

                    # Stage 1: DRAM-cold paired CUDA-Graph search (seed=31)
                    evals_spent += 1
                    s_dir = (
                        self.directory
                        / f"cycle-{cycle:02d}"
                        / f"micro-{evals_spent:02d}-{fam}-seed31"
                    )
                    m31 = self.microbenchmark(
                        incumbent, cand, fam, seed=31, stage_dir=s_dir, meta=meta
                    )
                    corr31_ok, _ = evaluate_micro_correctness(m31, fam)
                    correct31 = bool(m31.get("correct")) and corr31_ok
                    accepted31 = correct31 and bool(m31["timing"]["accepted"])
                    cycle_record["micro_trials"].append(
                        {
                            "family": fam,
                            "incumbent": incumbent.model_dump(),
                            "candidate": cand.model_dump(),
                            "stage": "search_seed31",
                            "correct": correct31,
                            "accepted": accepted31,
                            "result": m31,
                        }
                    )
                    if not accepted31:
                        continue

                    # Stage 2: Mandatory independent fresh-seed confirmation (seed=73)
                    evals_spent += 1
                    c_dir = (
                        self.directory
                        / f"cycle-{cycle:02d}"
                        / f"micro-{evals_spent:02d}-{fam}-seed73"
                    )
                    m73 = self.microbenchmark(
                        incumbent, cand, fam, seed=73, stage_dir=c_dir, meta=meta
                    )
                    corr73_ok, _ = evaluate_micro_correctness(m73, fam)
                    correct73 = bool(m73.get("correct")) and corr73_ok
                    accepted73 = correct73 and bool(m73["timing"]["accepted"])
                    cycle_record["micro_trials"].append(
                        {
                            "family": fam,
                            "incumbent": incumbent.model_dump(),
                            "candidate": cand.model_dump(),
                            "stage": "confirmation_seed73",
                            "correct": correct73,
                            "accepted": accepted73,
                            "result": m73,
                        }
                    )
                    if accepted73:
                        speedup73 = float(m73["timing"]["speedup"])
                        saving_us = float(fam_info["total_us"]) * (1.0 - 1.0 / speedup73)
                        cycle_record["confirmed_winners"].append(
                            {
                                "family": fam,
                                "policy": cand.model_dump(),
                                "speedup_seed31": m31["timing"]["speedup"],
                                "speedup_seed73": speedup73,
                                "lower_bound_seed73": m73["timing"]["lower_bound"],
                                "predicted_saving_us": saving_us,
                            }
                        )

            if not untried_found:
                stop_reason = "no_untried_supported_candidates"
                cycles_log.append(cycle_record)
                break

            # Stage 3: Full-Model End-to-End AB/BA Promotion Gate against Current Incumbent
            proposals = compose_qwen4_proposals(incumbent, cycle_record["confirmed_winners"])
            for prop in proposals:
                if model_evals_spent >= self.config.model_evaluations:
                    break
                mkey = (incumbent.key, prop.key)
                if mkey in attempted_model:
                    continue
                attempted_model.add(mkey)
                model_evals_spent += 1
                m_dir = self.directory / f"cycle-{cycle:02d}" / f"model-{model_evals_spent:02d}"
                verdict = self.verify_full_model(incumbent, prop, stage_dir=m_dir, meta=meta)
                cycle_record["model_trials"].append(
                    {
                        "incumbent": incumbent.model_dump(),
                        "candidate": prop.model_dump(),
                        "verdict": verdict,
                    }
                )
                if verdict["approved"]:
                    incumbent = prop
                    cycle_record["promoted"] = prop.model_dump()
                    lineage.append(
                        {
                            "step": len(lineage),
                            "cycle": cycle,
                            "policy": prop.model_dump(),
                            "speedup_vs_prev_incumbent": verdict["timing"]["speedup"],
                            "lower_bound_99": verdict["timing"]["lower_bound"],
                            "candidate_median_tok_s": verdict["candidate_median_tok_s"],
                        }
                    )
                    break

            cycles_log.append(cycle_record)
            write_json(
                self.directory / "progress.json",
                {
                    "run_id": self.run_id,
                    "cycles_completed": len(cycles_log),
                    "current_incumbent": incumbent.model_dump(),
                    "lineage": lineage,
                },
            )

        deployment_approved = incumbent.key != initial_incumbent.key
        if deployment_approved:
            write_json(
                self.directory / "approved-qwen4-megakernel-policy.json",
                incumbent.model_dump(),
            )

        report = {
            "run_id": self.run_id,
            "parent_run": self.config.parent_run,
            "initial_policy_path": (
                str(self.config.initial_policy_path)
                if self.config.initial_policy_path is not None
                else None
            ),
            "status": "promoted" if deployment_approved else "stopped",
            "stop_reason": stop_reason,
            "deployment_approved": deployment_approved,
            "scope": (
                "single-GPU SM120 Qwen4-35B-A3B (modelopt_fp4 NVFP4) megakernel policy evolution; "
                "MegaVerify compositional permission gate + fresh-seed DRAM-cold micro-confirmation + "
                "5-pair full-model CUDA-Graph AB/BA gate; never modifies persistent services"
            ),
            "identity": content_hash(
                {
                    "controller": meta["controller"],
                    "environment": meta["environment"],
                    "model_dir": str(self.config.model_dir),
                    "prompt": self.config.prompt,
                    "decode_tokens": self.config.decode_tokens,
                }
            ),
            "environment": meta["environment"],
            "initial_incumbent": initial_incumbent.model_dump(),
            "approved_incumbent": incumbent.model_dump(),
            "evaluations_spent": evals_spent,
            "model_evaluations_spent": model_evals_spent,
            "lineage": lineage,
            "cycles": cycles_log,
        }
        write_json(self.directory / "report.json", report)
        self.store.record(self.run_id, "qwen4_sm120_megakernel", report)
        return report

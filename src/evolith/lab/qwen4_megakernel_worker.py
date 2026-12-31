"""Offline-container SM120 GPU worker for single-GPU Qwen4-35B-A3B megakernel evolution.

Runs inside `harbor.cloud.com/sglang/sglang:v0.5.23` with `--network=none --ipc=private`
and a single visible SM120 GPU (`RTX 6000D` / `RTX 5090`). Implements four isolated subcommands:
  - `prepare`: verify SM120 capability, read-only checkpoint, and precompile SM120 CUDA `.so`
  - `observe`: profile steady-state CUDA kernels under the given policy and attribute family shares
  - `micro`: run DRAM-cold rotating-weight paired AB/BA CUDA-Graph microbenchmarks + accuracy gate
  - `abba`: run frozen-weight full-model 64-token alternating AB/BA CUDA-Graph trials
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import shutil
import struct
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

CUDA_EXTENSION_NAME = "evolith_sm120_qwen4_ext_v18"

# Shared by the model hooks and the isolated component benchmark.
GEMV_MODES = {
    "sm120_gemv_mlp8": 0,
    "sm120_gemv_r1": 1,
    "sm120_gemv_r2": 2,
    "sm120_gemv_cg": 3,
}

# These isolated variants are for controlled comparisons. Each hook
# accepts only its own variant plus the historical joint modes.
GDN_GEMV_MODES = {**GEMV_MODES, "sm120_gemv_cg_gdn": GEMV_MODES["sm120_gemv_cg"]}
QSA_GEMV_MODES = {**GEMV_MODES, "sm120_gemv_cg_qsa": GEMV_MODES["sm120_gemv_cg"]}

GATED_OUTPROJ_MODES = {
    "sm120_gated_outproj_v2": 0,
    "sm120_gated_outproj_early4": 1,
}

CPP_SOURCE = r"""
void run_hc_fused(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_res,
    torch::Tensor w_inject, torch::Tensor w_next_norm, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor combined_out, torch::Tensor next_normed_out, torch::Tensor next_mixed_out,
    torch::Tensor ws_gate_partials, torch::Tensor ws_act, torch::Tensor cta_epochs, torch::Tensor barriers,
    double eps, bool do_combine_norm, torch::Tensor hw_counter);

void run_hc_2bar(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_res,
    torch::Tensor w_inject, torch::Tensor w_next_norm, torch::Tensor w_down, torch::Tensor w_up,
    torch::Tensor combined_out, torch::Tensor next_normed_out, torch::Tensor next_mixed_out,
    torch::Tensor ws_act, torch::Tensor cta_epochs, torch::Tensor barriers,
    double eps, bool do_combine_norm, torch::Tensor hw_counter, bool early_up);

void run_megamoe(
    torch::Tensor x, torch::Tensor w_router, torch::Tensor w_sh_gate_up,
    torch::Tensor w_sh_down, torch::Tensor w_sh_scalar,
    torch::Tensor w13_q, torch::Tensor w13_sf, torch::Tensor a1, torch::Tensor g1,
    torch::Tensor w2_q, torch::Tensor w2_sf, torch::Tensor a2, torch::Tensor g2,
    torch::Tensor out, torch::Tensor ws_router_logits, torch::Tensor ws_sh_inter,
    torch::Tensor ws_sh_scale, torch::Tensor ws_xq, torch::Tensor ws_xs,
    torch::Tensor ws_z, torch::Tensor ws_zsf, torch::Tensor cta_epochs, torch::Tensor barriers,
    torch::Tensor hw_counter);

void run_megamoe_asymmetric(
    torch::Tensor x, torch::Tensor w_router, torch::Tensor w_sh_gate_up,
    torch::Tensor w_sh_down, torch::Tensor w_sh_scalar,
    torch::Tensor w13_q, torch::Tensor w13_sf, torch::Tensor a1, torch::Tensor g1,
    torch::Tensor w2_q, torch::Tensor w2_sf, torch::Tensor a2, torch::Tensor g2,
    torch::Tensor out, torch::Tensor ws_router_logits, torch::Tensor ws_sh_inter,
    torch::Tensor ws_sh_scale, torch::Tensor ws_xq, torch::Tensor ws_xs,
    torch::Tensor ws_z, torch::Tensor ws_zsf, torch::Tensor cta_epochs, torch::Tensor barriers,
    torch::Tensor hw_counter, bool packed);

torch::Tensor run_gemv_k2048(torch::Tensor x, torch::Tensor w, int mode, torch::Tensor hw_counter);

void run_gated_outproj(
    torch::Tensor x, torch::Tensor gate, torch::Tensor norm_w, torch::Tensor w_out,
    torch::Tensor out, double eps, int gate_mode, torch::Tensor hw_counter, int schedule);

void run_qsa_index_gemv(
    torch::Tensor x, torch::Tensor w_qk, torch::Tensor out, torch::Tensor hw_counter);
"""


_CUDA_CSRC_DIR = Path(__file__).resolve().parent / "qwen4_megakernel_csrc"
_CUDA_PART_FILES: tuple[str, ...] = ("kernels_part1.cuh", "kernels_part2.cuh")


def _load_cuda_source() -> str:
    return "\n" + "".join(
        (_CUDA_CSRC_DIR / name).read_text(encoding="utf-8") for name in _CUDA_PART_FILES
    )


CUDA_SOURCE = _load_cuda_source()

_EXT_CACHE = None


def emit_json(payload: dict) -> None:
    print("EVOLITH_QWEN4_JSON:" + json.dumps(payload, allow_nan=False), flush=True)


def get_sm120_ext():
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    from torch.utils.cpp_extension import load_inline

    _EXT_CACHE = load_inline(
        name=CUDA_EXTENSION_NAME,
        cpp_sources=CPP_SOURCE,
        cuda_sources=CUDA_SOURCE,
        functions=[
            "run_hc_fused",
            "run_hc_2bar",
            "run_megamoe",
            "run_megamoe_asymmetric",
            "run_gemv_k2048",
            "run_gated_outproj",
            "run_qsa_index_gemv",
        ],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_120a,code=sm_120a"],
        verbose=False,
    )
    return _EXT_CACHE


def prepare_ro_model_view(src: str = "/model", dst: str | None = None) -> str:
    if dst is None:
        dst = tempfile.mkdtemp(prefix=f"evolith_qwen4_ro_view_{os.getpid()}_")
        os.chmod(dst, 0o700)
    else:
        os.makedirs(dst, mode=0o700, exist_ok=True)
    for name in os.listdir(src):
        if name == "config.json":
            continue
        target = os.path.join(dst, name)
        if not os.path.lexists(target):
            os.symlink(os.path.join(src, name), target)
    with open(os.path.join(src, "config.json")) as f_cfg:
        cfg = json.load(f_cfg)
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    if "text_config" in cfg:
        cfg["text_config"]["model_type"] = "qwen4_exp_text"
    if "vision_config" in cfg:
        cfg["vision_config"]["model_type"] = "qwen4_exp"
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return dst


# Shared-memory layout (64 bytes) for zero-IPC parent <-> scheduler arm control & GPU hw counters:
#   int32 arm (0=incumbent, 1=candidate)
#   int32 reset_seq (incremented before a timed window to zero GPU device counters)
#   int32 sync_seq  (incremented after a timed window to flush GPU device counters into shm)
#   int32 megamoe_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 hc_fused_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 gdn_inproj_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 gated_outproj_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 qsa_index_dispatches (hardware atomicAdd count across eager + CUDA Graph replay)
#   int32 graph_recaptures
#   int32 qsa_qkv_dispatches
SHM_STRUCT = struct.Struct("<10i")


def init_control_shm(path: str) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        os.write(fd, b"\x00" * 64)
    finally:
        os.close(fd)


class IsolatedWorkerIPC:
    """Per-invocation private 0o700 SHM and scratch workspace preventing cross-run interference."""

    def __init__(
        self,
        tag: str,
        *,
        shm_base: str | None = None,
        tmp_base: str | None = None,
    ) -> None:
        self.tag = "".join(ch for ch in tag if ch.isalnum() or ch in ("-", "_")) or "run"
        if shm_base is not None:
            self._shm_base: str | None = shm_base
        elif os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            self._shm_base = "/dev/shm"
        else:
            self._shm_base = None
        self._tmp_base = tmp_base
        self.shm_dir: str = ""
        self.work_dir: str = ""
        self.shm_path: str = ""
        self.site_dir: str = ""
        self.prof_dir: str = ""
        self.model_view_dir: str = ""

    def __enter__(self) -> IsolatedWorkerIPC:
        run_tok = os.environ.get("EVOLITH_QWEN4_RUN_ID", "local")
        safe_tok = "".join(ch for ch in run_tok if ch.isalnum() or ch in ("-", "_"))[:32] or "local"
        prefix = f"evolith_qwen4_{safe_tok}_{self.tag}_{os.getpid()}_"
        self.shm_dir = tempfile.mkdtemp(prefix=prefix, dir=self._shm_base)
        os.chmod(self.shm_dir, 0o700)
        self.work_dir = tempfile.mkdtemp(prefix=prefix, dir=self._tmp_base)
        os.chmod(self.work_dir, 0o700)
        self.shm_path = os.path.join(self.shm_dir, "ctrl.shm")
        self.site_dir = os.path.join(self.work_dir, "site")
        self.prof_dir = os.path.join(self.work_dir, "prof")
        self.model_view_dir = os.path.join(self.work_dir, "ro_model_view")
        os.makedirs(self.site_dir, mode=0o700, exist_ok=True)
        os.makedirs(self.prof_dir, mode=0o700, exist_ok=True)
        os.makedirs(self.model_view_dir, mode=0o700, exist_ok=True)
        init_control_shm(self.shm_path)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.shm_dir:
            shutil.rmtree(self.shm_dir, ignore_errors=True)
        if self.work_dir:
            shutil.rmtree(self.work_dir, ignore_errors=True)


MICRO_ACCURACY_BOUNDS: dict[str, dict[str, float]] = {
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


def compute_micro_accuracy_metrics(
    candidate_vals: object,
    incumbent_vals: object,
    ref64_vals: object,
    *,
    family: str,
    immutable_ok: bool,
    finite_ok: bool,
) -> dict[str, Any]:
    """Compute magnitude-sensitive + directional errors against both incumbent and FP64 reference."""
    cnd = np.asarray(candidate_vals, dtype=np.float64).reshape(-1)
    inc = np.asarray(incumbent_vals, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref64_vals, dtype=np.float64).reshape(-1)
    if cnd.shape != inc.shape or cnd.shape != ref.shape or cnd.size == 0:
        raise ValueError(
            f"Mismatched accuracy tensor shapes: cnd={cnd.shape}, inc={inc.shape}, ref={ref.shape}"
        )

    all_finite = bool(
        finite_ok and np.isfinite(cnd).all() and np.isfinite(inc).all() and np.isfinite(ref).all()
    )
    if not all_finite:
        return {
            "correct": False,
            "immutable_preserved": bool(immutable_ok),
            "finite": False,
            "max_abs_vs_incumbent": float("inf"),
            "rel_l2_vs_incumbent": float("inf"),
            "cos_vs_incumbent": 0.0,
            "max_abs_vs_fp64": float("inf"),
            "rel_l2_vs_fp64": float("inf"),
            "norm_ratio_vs_fp64": 0.0,
            "cos_vs_fp64": 0.0,
        }

    cnd_norm = float(np.linalg.norm(cnd))
    inc_norm = float(np.linalg.norm(inc))
    ref_norm = float(np.linalg.norm(ref))

    diff_inc = cnd - inc
    diff_ref = cnd - ref
    max_abs_vs_inc = float(np.max(np.abs(diff_inc)))
    max_abs_vs_fp64 = float(np.max(np.abs(diff_ref)))

    if inc_norm > 1e-12:
        rel_l2_vs_inc = float(np.linalg.norm(diff_inc) / inc_norm)
        cos_vs_inc = float(np.dot(cnd, inc) / (cnd_norm * inc_norm)) if cnd_norm > 1e-12 else 0.0
    else:
        rel_l2_vs_inc = max_abs_vs_inc
        cos_vs_inc = 1.0 if cnd_norm <= 1e-12 else 0.0

    if ref_norm > 1e-12:
        rel_l2_vs_fp64 = float(np.linalg.norm(diff_ref) / ref_norm)
        norm_ratio_vs_fp64 = float(cnd_norm / ref_norm)
        cos_vs_fp64 = float(np.dot(cnd, ref) / (cnd_norm * ref_norm)) if cnd_norm > 1e-12 else 0.0
    else:
        rel_l2_vs_fp64 = max_abs_vs_fp64
        norm_ratio_vs_fp64 = 1.0 if cnd_norm <= 1e-12 else float("inf")
        cos_vs_fp64 = 1.0 if cnd_norm <= 1e-12 else 0.0

    bounds = MICRO_ACCURACY_BOUNDS.get(family, MICRO_ACCURACY_BOUNDS["default_bf16"])
    correct = bool(
        immutable_ok
        and all_finite
        and math.isfinite(rel_l2_vs_inc)
        and math.isfinite(rel_l2_vs_fp64)
        and math.isfinite(norm_ratio_vs_fp64)
        and max_abs_vs_inc <= bounds["max_abs_vs_incumbent"]
        and rel_l2_vs_inc <= bounds["rel_l2_vs_incumbent"]
        and cos_vs_inc >= bounds["min_cos_vs_incumbent"]
        and max_abs_vs_fp64 <= bounds["max_abs_vs_fp64"]
        and rel_l2_vs_fp64 <= bounds["rel_l2_vs_fp64"]
        and bounds["min_norm_ratio_vs_fp64"]
        <= norm_ratio_vs_fp64
        <= bounds["max_norm_ratio_vs_fp64"]
        and cos_vs_fp64 >= bounds["min_cos_vs_fp64"]
    )
    return {
        "correct": correct,
        "immutable_preserved": bool(immutable_ok),
        "finite": True,
        "max_abs_vs_incumbent": round(max_abs_vs_inc, 6),
        "rel_l2_vs_incumbent": round(rel_l2_vs_inc, 6),
        "cos_vs_incumbent": round(cos_vs_inc, 7),
        "max_abs_vs_fp64": round(max_abs_vs_fp64, 6),
        "rel_l2_vs_fp64": round(rel_l2_vs_fp64, 6),
        "norm_ratio_vs_fp64": round(norm_ratio_vs_fp64, 6),
        "cos_vs_fp64": round(cos_vs_fp64, 7),
    }


def write_control_arm(path: str, arm: int, reset_counters: bool = True) -> None:
    with open(path, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 64)
        _, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt = (
            SHM_STRUCT.unpack_from(mm, 0)
        )
        if reset_counters:
            rst_seq += 1
            SHM_STRUCT.pack_into(mm, 0, arm, rst_seq, syn_seq, 0, 0, 0, 0, 0, r_cnt, 0)
        else:
            SHM_STRUCT.pack_into(
                mm, 0, arm, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt
            )
        mm.flush()
        mm.close()


def read_control_counters(path: str) -> dict:
    with open(path, "rb") as f:
        data = f.read(64)
    arm, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt = (
        SHM_STRUCT.unpack_from(data, 0)
    )
    return {
        "arm": arm,
        "reset_seq": rst_seq,
        "sync_seq": syn_seq,
        "megamoe": m_cnt,
        "hc_fused": h_cnt,
        "wide_gemv": g_cnt + qkv_cnt,
        "gdn_inproj": g_cnt,
        "qsa_qkv": qkv_cnt,
        "gated_outproj": o_cnt,
        "qsa_index": q_cnt,
        "graph_recaptures": r_cnt,
    }


def sync_and_read_counters(path: str, llm, probe_input=None) -> dict:
    """Trigger an untimed 1-token forward so scheduler snapshots GPU device counters into shm."""
    with open(path, "r+b") as f:
        mm = mmap.mmap(f.fileno(), 64)
        arm, rst_seq, syn_seq, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt = (
            SHM_STRUCT.unpack_from(mm, 0)
        )
        SHM_STRUCT.pack_into(
            mm, 0, arm, rst_seq, syn_seq + 1, m_cnt, h_cnt, g_cnt, o_cnt, q_cnt, r_cnt, qkv_cnt
        )
        mm.flush()
        mm.close()
    llm.flush_cache()
    if isinstance(probe_input, list):
        _ = llm.generate(
            input_ids=probe_input[:2] or [1],
            sampling_params={"temperature": 0.0, "max_new_tokens": 1},
        )
    else:
        _ = llm.generate(
            str(probe_input or "Hi"),
            {"temperature": 0.0, "max_new_tokens": 1},
        )
    llm.flush_cache()
    return read_control_counters(path)


def install_scheduler_hooks() -> None:
    """Lazy scheduler-only hook invoked via sitecustomize inside sglang::scheduler."""
    cfg_raw = os.environ.get("EVOLITH_QWEN4_HOOK_CONFIG")
    if not cfg_raw:
        return
    hook_cfg = json.loads(cfg_raw)
    policies = [hook_cfg["arm0_policy"], hook_cfg["arm1_policy"]]
    shm_path = hook_cfg["shm_path"]

    from sglang.srt.model_executor import model_runner as mr_mod
    from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
        capture_decode_graph,
    )

    orig_load_model = mr_mod.ModelRunner.load_model
    orig_forward_raw = mr_mod.ModelRunner._forward_raw

    state = {
        "active_arm": 0,
        "active_policy": policies[0],
        "last_reset_seq": 0,
        "last_sync_seq": 0,
        "capturing": False,
        "mm": None,
        "ext": None,
        "gpu_counters": None,
        "hc_modules": [],
        "gdn_modules": [],
        "qsa_modules": [],
        "active_qsa_layer": None,
    }

    def _has_hc_mix(hc_mod) -> bool:
        return (
            hc_mod is not None
            and getattr(hc_mod, "hidden_size", 0) == 2048
            and getattr(hc_mod, "hc_count", 0) == 4
            and getattr(hc_mod, "input_mix_weight_down", None) is not None
            and getattr(hc_mod, "input_mix_weight_up", None) is not None
        )

    def patched_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        import torch
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
            grouped_gemma_rmsnorm,
        )
        from sglang.srt.layers.hyperconnection import GatedResidual
        from sglang.srt.models import qwen4_exp as qwen4_exp_mod
        from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
        from sglang.srt.models.qwen3_5 import (
            Qwen3_5AttentionDecoderLayer,
            Qwen3_5GatedDeltaNet,
        )

        f_shm = open(shm_path, "r+b")
        state["shm_file"] = f_shm
        state["mm"] = mmap.mmap(f_shm.fileno(), 64)
        ext = get_sm120_ext()
        state["ext"] = ext
        dev = self.device
        gpu_counters = torch.zeros((6,), dtype=torch.int32, device=dev)
        state["gpu_counters"] = gpu_counters

        # Resolve language model decoder layers to wire `next_hc` across layer boundaries
        lm = getattr(self.model, "language_model", self.model)
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            lm = lm.model
        layers = list(getattr(lm, "layers", []))
        final_mixer = getattr(lm, "hyper_connection_mixer", None)

        all_hcs = []
        for idx, lyr in enumerate(layers):
            ahc = getattr(lyr, "attn_hyper_connection", None)
            mhc = getattr(lyr, "mlp_hyper_connection", None)
            if ahc is not None and mhc is not None:
                ahc._evolith_next_hc = mhc if _has_hc_mix(mhc) else None
                all_hcs.extend([ahc, mhc])
                if idx + 1 < len(layers):
                    nlyr = layers[idx + 1]
                    target_nhc = getattr(nlyr, "attn_hyper_connection", None)
                    mhc._evolith_next_hc = (
                        target_nhc
                        if getattr(nlyr, "ple", None) is None and _has_hc_mix(target_nhc)
                        else None
                    )
                else:
                    mhc._evolith_next_hc = final_mixer if _has_hc_mix(final_mixer) else None
        if final_mixer is not None:
            final_mixer._evolith_next_hc = None
            all_hcs.append(final_mixer)

        for hc in all_hcs:
            if _has_hc_mix(hc):
                hc._evolith_ws = {
                    "comb": torch.empty((1, 8192), dtype=torch.bfloat16, device=dev),
                    "norm": torch.empty((1, 8192), dtype=torch.bfloat16, device=dev),
                    "mix": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "solo_mix": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "gp": torch.empty((32,), dtype=torch.float32, device=dev),
                    "act": torch.empty((256,), dtype=torch.bfloat16, device=dev),
                    "epochs": torch.zeros((256,), dtype=torch.int32, device=dev),
                    "bars": torch.zeros((3,), dtype=torch.int32, device=dev),
                    "epochs_2b": torch.zeros((256,), dtype=torch.int32, device=dev),
                    "bars_2b": torch.zeros((2,), dtype=torch.int32, device=dev),
                    "dummy_1": torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev),
                    "dummy_4": torch.zeros((4, 8192), dtype=torch.bfloat16, device=dev),
                    "dummy_8": torch.zeros((1, 8192), dtype=torch.bfloat16, device=dev),
                    "hw_cnt": gpu_counters[1:2],
                }
                hc._evolith_precomputed = None
                state["hc_modules"].append(hc)

        for mod in self.model.modules():
            if (
                isinstance(mod, Qwen2MoeSparseMoeBlock)
                and getattr(mod, "shared_expert", None) is not None
            ):
                exp = mod.experts
                if hasattr(exp, "w13_blockscale_swizzled") and exp.w13_weight.shape[0] == 256:
                    mod._evolith_moe_ws = {
                        "out": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                        "rl": torch.empty((256,), dtype=torch.float32, device=dev),
                        "shi": torch.empty((512,), dtype=torch.bfloat16, device=dev),
                        "shs": torch.empty((1,), dtype=torch.float32, device=dev),
                        "xq": torch.empty((256,), dtype=torch.int32, device=dev),
                        "xs": torch.empty((128,), dtype=torch.uint8, device=dev),
                        "z": torch.empty((512,), dtype=torch.int32, device=dev),
                        "zsf": torch.empty((256,), dtype=torch.uint8, device=dev),
                        "epochs": torch.zeros((128,), dtype=torch.int32, device=dev),
                        "bars": torch.zeros((2,), dtype=torch.int32, device=dev),
                        "epochs_asym": torch.zeros((152,), dtype=torch.int32, device=dev),
                        "bars_asym": torch.zeros((2,), dtype=torch.int32, device=dev),
                        "w13_u8": exp.w13_weight.view(torch.uint8),
                        "w13_sf_u8": exp.w13_blockscale_swizzled.view(torch.uint8).reshape(-1),
                        "g1": exp.w13_input_scale_quant.reshape(1),
                        "w2_u8": exp.w2_weight.view(torch.uint8),
                        "w2_sf_u8": exp.w2_blockscale_swizzled.view(torch.uint8).reshape(-1),
                        "g2": exp.w2_input_scale_quant.reshape(1),
                        "sh_scalar": mod.shared_expert_gate.weight.squeeze(0),
                        "hw_cnt": gpu_counters[0:1],
                    }

        if not getattr(GatedResidual, "_evolith_patched", False):
            orig_comb_norm = GatedResidual.combine_and_normalize
            orig_mix = GatedResidual.mix

            def patched_comb_norm(hc_self, block_output, residuals, next_norm):
                pol = state["active_policy"]
                hc_bk = pol.get("hc_backend", "stock_3kernel")
                ws = getattr(hc_self, "_evolith_ws", None)
                nhc = getattr(hc_self, "_evolith_next_hc", None)
                if (
                    hc_bk
                    in (
                        "sm120_hc_fused_persistent",
                        "sm120_hc_2bar_persistent",
                        "sm120_hc_2bar_shared_mix",
                    )
                    and ws is not None
                    and nhc is not None
                    and next_norm is not None
                    and block_output.ndim == 2
                    and block_output.shape[0] == 1
                    and block_output.dtype == torch.bfloat16
                ):
                    hyper_input, hyper_input_normed, _ = residuals
                    if hc_bk in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
                        ext.run_hc_2bar(
                            block_output,
                            hyper_input,
                            hyper_input_normed,
                            hc_self.block_inject_weight.weight,
                            next_norm.weight,
                            nhc.input_mix_weight_down.weight,
                            nhc.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["mix"],
                            ws["act"],
                            ws["epochs_2b"],
                            ws["bars_2b"],
                            float(next_norm.variance_epsilon),
                            True,
                            ws["hw_cnt"],
                            hc_bk == "sm120_hc_2bar_shared_mix",
                        )
                    else:
                        ext.run_hc_fused(
                            block_output,
                            hyper_input,
                            hyper_input_normed,
                            hc_self.block_inject_weight.weight,
                            next_norm.weight,
                            nhc.input_mix_weight_down.weight,
                            nhc.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["mix"],
                            ws["gp"],
                            ws["act"],
                            ws["epochs"],
                            ws["bars"],
                            float(next_norm.variance_epsilon),
                            True,
                            ws["hw_cnt"],
                        )
                    nhc._evolith_precomputed = (ws["norm"].data_ptr(), ws["mix"])
                    return ws["comb"], ws["norm"]
                return orig_comb_norm(hc_self, block_output, residuals, next_norm)

            def patched_mix(hc_self, hyper_input, normalized_input=None):
                pol = state["active_policy"]
                hc_bk = pol.get("hc_backend", "stock_3kernel")
                ws = getattr(hc_self, "_evolith_ws", None)
                if (
                    hc_bk
                    in (
                        "sm120_hc_fused_persistent",
                        "sm120_hc_2bar_persistent",
                        "sm120_hc_2bar_shared_mix",
                    )
                    and ws is not None
                    and hyper_input.ndim == 2
                    and hyper_input.shape[0] == 1
                    and hyper_input.dtype == torch.bfloat16
                ):
                    pre = getattr(hc_self, "_evolith_precomputed", None)
                    if (
                        normalized_input is not None
                        and pre is not None
                        and normalized_input.data_ptr() == pre[0]
                    ):
                        hc_self._evolith_precomputed = None
                        return pre[1], (hyper_input, normalized_input, None)

                    normed = (
                        normalized_input
                        if normalized_input is not None
                        else grouped_gemma_rmsnorm(
                            hyper_input,
                            hc_self.hc_norm.weight,
                            2048,
                            float(hc_self.hc_norm.variance_epsilon),
                        )
                    )
                    if hc_bk in ("sm120_hc_2bar_persistent", "sm120_hc_2bar_shared_mix"):
                        ext.run_hc_2bar(
                            ws["dummy_1"],
                            ws["dummy_8"],
                            normed,
                            ws["dummy_4"],
                            ws["dummy_8"].squeeze(0),
                            hc_self.input_mix_weight_down.weight,
                            hc_self.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["solo_mix"],
                            ws["act"],
                            ws["epochs_2b"],
                            ws["bars_2b"],
                            1e-6,
                            False,
                            ws["hw_cnt"],
                            hc_bk == "sm120_hc_2bar_shared_mix",
                        )
                    else:
                        ext.run_hc_fused(
                            ws["dummy_1"],
                            ws["dummy_8"],
                            normed,
                            ws["dummy_4"],
                            ws["dummy_8"].squeeze(0),
                            hc_self.input_mix_weight_down.weight,
                            hc_self.input_mix_weight_up.weight,
                            ws["comb"],
                            ws["norm"],
                            ws["solo_mix"],
                            ws["gp"],
                            ws["act"],
                            ws["epochs"],
                            ws["bars"],
                            1e-6,
                            False,
                            ws["hw_cnt"],
                        )
                    return ws["solo_mix"], (hyper_input, normed, None)
                return orig_mix(hc_self, hyper_input, normalized_input=normalized_input)

            GatedResidual.combine_and_normalize = patched_comb_norm
            GatedResidual.mix = patched_mix
            GatedResidual._evolith_patched = True

        if not getattr(Qwen2MoeSparseMoeBlock, "_evolith_patched", False):
            orig_moe_fwd = Qwen2MoeSparseMoeBlock.forward

            def patched_moe_fwd(moe_self, hidden_states, forward_batch=None, **kw):
                pol = state["active_policy"]
                moe_bk = pol.get("moe_backend", "stock_cutlass")
                ws = getattr(moe_self, "_evolith_moe_ws", None)
                if (
                    moe_bk
                    in (
                        "sm120_megamoe_persistent",
                        "sm120_megamoe_asymmetric",
                        "sm120_megamoe_packed",
                    )
                    and ws is not None
                    and not kw.get("defer_finalize", False)
                    and hidden_states.ndim == 2
                    and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] == 2048
                    and hidden_states.dtype == torch.bfloat16
                ):
                    if moe_bk in ("sm120_megamoe_asymmetric", "sm120_megamoe_packed"):
                        ext.run_megamoe_asymmetric(
                            hidden_states,
                            moe_self.gate.weight,
                            moe_self.shared_expert.gate_up_proj.weight,
                            moe_self.shared_expert.down_proj.weight,
                            ws["sh_scalar"],
                            ws["w13_u8"],
                            ws["w13_sf_u8"],
                            moe_self.experts.g1_alphas,
                            ws["g1"],
                            ws["w2_u8"],
                            ws["w2_sf_u8"],
                            moe_self.experts.g2_alphas,
                            ws["g2"],
                            ws["out"],
                            ws["rl"],
                            ws["shi"],
                            ws["shs"],
                            ws["xq"],
                            ws["xs"],
                            ws["z"],
                            ws["zsf"],
                            ws["epochs_asym"],
                            ws["bars_asym"],
                            ws["hw_cnt"],
                            moe_bk == "sm120_megamoe_packed",
                        )
                    else:
                        ext.run_megamoe(
                            hidden_states,
                            moe_self.gate.weight,
                            moe_self.shared_expert.gate_up_proj.weight,
                            moe_self.shared_expert.down_proj.weight,
                            ws["sh_scalar"],
                            ws["w13_u8"],
                            ws["w13_sf_u8"],
                            moe_self.experts.g1_alphas,
                            ws["g1"],
                            ws["w2_u8"],
                            ws["w2_sf_u8"],
                            moe_self.experts.g2_alphas,
                            ws["g2"],
                            ws["out"],
                            ws["rl"],
                            ws["shi"],
                            ws["shs"],
                            ws["xq"],
                            ws["xs"],
                            ws["z"],
                            ws["zsf"],
                            ws["epochs"],
                            ws["bars"],
                            ws["hw_cnt"],
                        )
                    return ws["out"]
                return orig_moe_fwd(moe_self, hidden_states, forward_batch=forward_batch, **kw)

            Qwen2MoeSparseMoeBlock.forward = patched_moe_fwd
            Qwen2MoeSparseMoeBlock._evolith_patched = True

        if not getattr(Qwen3_5GatedDeltaNet, "_evolith_patched", False):
            orig_in_proj = Qwen3_5GatedDeltaNet._forward_input_proj

            def patched_in_proj(gdn_self, hidden_states):
                pol = state["active_policy"]
                gemv_bk = pol.get("wide_gemv_backend", "stock_cublas")
                w_fused = getattr(gdn_self, "_fused_in_proj_weight", None)
                if (
                    gemv_bk in GDN_GEMV_MODES
                    and w_fused is not None
                    and state["gpu_counters"] is not None
                    and isinstance(hidden_states, torch.Tensor)
                    and hidden_states.ndim == 2
                    and hidden_states.shape[0] == 1
                    and hidden_states.shape[1] == 2048
                    and hidden_states.is_contiguous()
                    and hidden_states.dtype == torch.bfloat16
                ):
                    mode = GDN_GEMV_MODES[gemv_bk]
                    w_mat = w_fused if w_fused.shape[1] == 2048 else w_fused.t().contiguous()
                    fused_out = ext.run_gemv_k2048(
                        hidden_states, w_mat, mode, state["gpu_counters"][2:3]
                    )
                    sp = gdn_self._fused_in_proj_qkvz_width
                    return fused_out[:, :sp], fused_out[:, sp:]
                return orig_in_proj(gdn_self, hidden_states)

            Qwen3_5GatedDeltaNet._forward_input_proj = patched_in_proj
            Qwen3_5GatedDeltaNet._evolith_patched = True

        # Wire per-instance GDN norm+out_proj fusion, QSA gate+o_proj / qkv_proj, and QSAIndexer index_qk_proj
        for mod in self.model.modules():
            if (
                isinstance(mod, Qwen3_5GatedDeltaNet)
                and not getattr(mod, "_evolith_outp_hooked", False)
                and hasattr(mod, "norm")
                and hasattr(mod, "out_proj")
                and getattr(mod.out_proj, "weight", None) is not None
                and tuple(mod.out_proj.weight.shape) == (2048, 4096)
                and tuple(mod.norm.weight.shape) == (128,)
            ):
                d4096 = torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev)
                gdn_ws = {
                    "out": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "dummy_4096": d4096,
                    "dummy_32_128": d4096.view(32, 128),
                    "eps": float(getattr(mod.norm, "eps", 1e-6)),
                    "gate_mode": (
                        1 if getattr(mod.norm, "activation", "sigmoid") in ("silu", "swish") else 0
                    ),
                    "hw_cnt": gpu_counters[3:4],
                }
                mod._evolith_gdn_ws = gdn_ws
                mod._evolith_precomputed_out = None
                state["gdn_modules"].append(mod)
                orig_gdn_norm_fwd = mod.norm.forward
                orig_gdn_outp_fwd = mod.out_proj.forward

                def _make_gdn_hooks(m_ref, ws_ref, orig_nf, orig_of):
                    def _norm_fwd(x, z=None, *a, **kw):
                        pol = state["active_policy"]
                        if (
                            pol.get("gated_outproj_backend", "stock_separate")
                            in GATED_OUTPROJ_MODES
                            and z is not None
                            and not a
                            and not kw
                            and isinstance(x, torch.Tensor)
                            and isinstance(z, torch.Tensor)
                            and tuple(x.shape) == (32, 128)
                            and tuple(z.shape) == (32, 128)
                            and x.is_contiguous()
                            and z.is_contiguous()
                            and x.dtype == torch.bfloat16
                            and z.dtype == torch.bfloat16
                        ):
                            ext.run_gated_outproj(
                                x,
                                z,
                                m_ref.norm.weight,
                                m_ref.out_proj.weight,
                                ws_ref["out"],
                                ws_ref["eps"],
                                ws_ref["gate_mode"],
                                ws_ref["hw_cnt"],
                                GATED_OUTPROJ_MODES[pol["gated_outproj_backend"]],
                            )
                            m_ref._evolith_precomputed_out = (
                                ws_ref["dummy_4096"].data_ptr(),
                                ws_ref["out"],
                            )
                            return ws_ref["dummy_32_128"]
                        return orig_nf(x, z, *a, **kw)

                    def _outp_fwd(inp, *a, **kw):
                        pre = m_ref._evolith_precomputed_out
                        if (
                            pre is not None
                            and isinstance(inp, torch.Tensor)
                            and inp.data_ptr() == pre[0]
                        ):
                            m_ref._evolith_precomputed_out = None
                            return pre[1], None
                        m_ref._evolith_precomputed_out = None
                        return orig_of(inp, *a, **kw)

                    return _norm_fwd, _outp_fwd

                mod.norm.forward, mod.out_proj.forward = _make_gdn_hooks(
                    mod, gdn_ws, orig_gdn_norm_fwd, orig_gdn_outp_fwd
                )
                mod._evolith_outp_hooked = True

            if (
                isinstance(mod, Qwen3_5AttentionDecoderLayer)
                and not getattr(mod, "_evolith_qsa_hooked", False)
                and hasattr(mod, "o_proj")
                and getattr(mod.o_proj, "weight", None) is not None
                and tuple(mod.o_proj.weight.shape) == (2048, 4096)
            ):
                qsa_ws = {
                    "out": torch.empty((1, 2048), dtype=torch.bfloat16, device=dev),
                    "dummy_4096": torch.zeros((1, 4096), dtype=torch.bfloat16, device=dev),
                    "dummy_norm_w": torch.ones((128,), dtype=torch.bfloat16, device=dev),
                    "hw_cnt_outp": gpu_counters[3:4],
                    "hw_cnt_gemv": gpu_counters[5:6],
                }
                mod._evolith_qsa_ws = qsa_ws
                mod._evolith_precomputed_o = None
                state["qsa_modules"].append(mod)
                orig_sa = mod.self_attention
                orig_oproj_fwd = mod.o_proj.forward

                def _make_qsa_hooks(m_ref, ws_ref, orig_sa_fn, orig_op_fn):
                    def _sa_wrapped(*a, **kw):
                        prev = state["active_qsa_layer"]
                        state["active_qsa_layer"] = m_ref
                        try:
                            return orig_sa_fn(*a, **kw)
                        finally:
                            state["active_qsa_layer"] = prev

                    def _op_fwd(inp, *a, **kw):
                        pre = m_ref._evolith_precomputed_o
                        if (
                            pre is not None
                            and isinstance(inp, torch.Tensor)
                            and inp.data_ptr() == pre[0]
                        ):
                            m_ref._evolith_precomputed_o = None
                            return pre[1], None
                        m_ref._evolith_precomputed_o = None
                        return orig_op_fn(inp, *a, **kw)

                    return _sa_wrapped, _op_fwd

                mod.self_attention, mod.o_proj.forward = _make_qsa_hooks(
                    mod, qsa_ws, orig_sa, orig_oproj_fwd
                )

                if (
                    hasattr(mod, "qkv_proj")
                    and getattr(mod.qkv_proj, "weight", None) is not None
                    and mod.qkv_proj.weight.ndim == 2
                    and mod.qkv_proj.weight.shape[1] == 2048
                ):
                    orig_qkv_fwd = mod.qkv_proj.forward

                    def _make_qkv_hook(m_ref, ws_ref, orig_qf):
                        def _qkv_fwd(inp, *a, **kw):
                            pol = state["active_policy"]
                            gbk = pol.get("wide_gemv_backend", "stock_cublas")
                            if (
                                gbk in QSA_GEMV_MODES
                                and not a
                                and not kw
                                and isinstance(inp, torch.Tensor)
                                and tuple(inp.shape) == (1, 2048)
                                and inp.is_contiguous()
                                and inp.dtype == torch.bfloat16
                            ):
                                mode = QSA_GEMV_MODES[gbk]
                                return (
                                    ext.run_gemv_k2048(
                                        inp, m_ref.qkv_proj.weight, mode, ws_ref["hw_cnt_gemv"]
                                    ),
                                    None,
                                )
                            return orig_qf(inp, *a, **kw)

                        return _qkv_fwd

                    mod.qkv_proj.forward = _make_qkv_hook(mod, qsa_ws, orig_qkv_fwd)

                idx_mod = getattr(mod, "indexer", None)
                if (
                    idx_mod is not None
                    and hasattr(idx_mod, "index_qk_proj")
                    and getattr(idx_mod.index_qk_proj, "weight", None) is not None
                    and tuple(idx_mod.index_qk_proj.weight.shape) == (640, 2048)
                ):
                    qidx_ws = {
                        "out": torch.empty((1, 640), dtype=torch.bfloat16, device=dev),
                        "hw_cnt": gpu_counters[4:5],
                    }
                    orig_qidx_fwd = idx_mod.index_qk_proj.forward

                    def _make_qidx_hook(im_ref, qw_ref, orig_if):
                        def _qidx_fwd(inp, *a, **kw):
                            pol = state["active_policy"]
                            if (
                                pol.get("qsa_index_backend", "stock_cublas")
                                == "sm120_qsa_index_gemv"
                                and not a
                                and not kw
                                and isinstance(inp, torch.Tensor)
                                and tuple(inp.shape) == (1, 2048)
                                and inp.is_contiguous()
                                and inp.dtype == torch.bfloat16
                            ):
                                ext.run_qsa_index_gemv(
                                    inp,
                                    im_ref.index_qk_proj.weight,
                                    qw_ref["out"],
                                    qw_ref["hw_cnt"],
                                )
                                return qw_ref["out"], None
                            return orig_if(inp, *a, **kw)

                        return _qidx_fwd

                    idx_mod.index_qk_proj.forward = _make_qidx_hook(idx_mod, qidx_ws, orig_qidx_fwd)

                mod._evolith_qsa_hooked = True

        if not getattr(qwen4_exp_mod, "_evolith_sigmul_patched", False):
            orig_sigmul = qwen4_exp_mod.fused_sigmoid_mul

            def patched_qsa_sigmul(x, gate, inplace=False, *a, **kw):
                qsa_lyr = state["active_qsa_layer"]
                pol = state["active_policy"]
                if (
                    qsa_lyr is not None
                    and pol.get("gated_outproj_backend", "stock_separate") in GATED_OUTPROJ_MODES
                    and not a
                    and not kw
                    and isinstance(x, torch.Tensor)
                    and isinstance(gate, torch.Tensor)
                    and x.shape[0] == 1
                    and x.numel() == 4096
                    and gate.numel() == 4096
                    and x.is_contiguous()
                    and gate.is_contiguous()
                    and x.dtype == torch.bfloat16
                    and gate.dtype == torch.bfloat16
                ):
                    ws_q = qsa_lyr._evolith_qsa_ws
                    ext.run_gated_outproj(
                        x,
                        gate,
                        ws_q["dummy_norm_w"],
                        qsa_lyr.o_proj.weight,
                        ws_q["out"],
                        1e-6,
                        2,
                        ws_q["hw_cnt_outp"],
                        GATED_OUTPROJ_MODES[pol["gated_outproj_backend"]],
                    )
                    qsa_lyr._evolith_precomputed_o = (
                        ws_q["dummy_4096"].data_ptr(),
                        ws_q["out"],
                    )
                    return ws_q["dummy_4096"]
                return orig_sigmul(x, gate, *a, inplace=inplace, **kw)

            qwen4_exp_mod.fused_sigmoid_mul = patched_qsa_sigmul
            qwen4_exp_mod._evolith_sigmul_patched = True

        return res

    def patched_forward_raw(self, forward_batch, *args, **kwargs):
        mm = state["mm"]
        if mm is not None and not self.is_draft_worker and not state["capturing"]:
            arm, rst_seq, syn_seq, m_c, h_c, g_c, o_c, q_c, r_c, qkv_c = SHM_STRUCT.unpack_from(
                mm, 0
            )
            dirty = False
            if syn_seq != state["last_sync_seq"]:
                state["last_sync_seq"] = syn_seq
                if state["gpu_counters"] is not None:
                    g_vals = state["gpu_counters"].cpu().tolist()
                    m_c, h_c, g_c, o_c, q_c, qkv_c = (
                        int(g_vals[0]),
                        int(g_vals[1]),
                        int(g_vals[2]),
                        int(g_vals[3]),
                        int(g_vals[4]),
                        int(g_vals[5]),
                    )
                dirty = True
            if arm != state["active_arm"]:
                state["active_arm"] = arm
                state["active_policy"] = policies[arm]
                for hc in state["hc_modules"]:
                    hc._evolith_precomputed = None
                for gm in state["gdn_modules"]:
                    gm._evolith_precomputed_out = None
                for qm in state["qsa_modules"]:
                    qm._evolith_precomputed_o = None
                if self.decode_cuda_graph_runner is not None:
                    import gc

                    import torch

                    state["capturing"] = True
                    try:
                        torch.cuda.synchronize()
                        self.decode_cuda_graph_runner = None
                        gc.collect()
                        cap = capture_decode_graph(model_runner=self)
                        self.decode_cuda_graph_runner = cap.runner
                        torch.cuda.synchronize()
                    finally:
                        state["capturing"] = False
                        for hc in state["hc_modules"]:
                            hc._evolith_precomputed = None
                        for gm in state["gdn_modules"]:
                            gm._evolith_precomputed_out = None
                        for qm in state["qsa_modules"]:
                            qm._evolith_precomputed_o = None
                    r_c += 1
                    dirty = True
            if rst_seq != state["last_reset_seq"]:
                state["last_reset_seq"] = rst_seq
                if state["gpu_counters"] is not None:
                    state["gpu_counters"].zero_()
            if dirty:
                SHM_STRUCT.pack_into(
                    mm, 0, arm, rst_seq, syn_seq, m_c, h_c, g_c, o_c, q_c, r_c, qkv_c
                )
        return orig_forward_raw(self, forward_batch, *args, **kwargs)

    mr_mod.ModelRunner.load_model = patched_load_model
    mr_mod.ModelRunner._forward_raw = patched_forward_raw


def setup_sitecustomize_env(
    arm0_policy: dict,
    arm1_policy: dict,
    shm_path: str,
    *,
    site_dir: str,
) -> None:
    os.makedirs(site_dir, mode=0o700, exist_ok=True)
    worker_dir = str(Path(__file__).resolve().parent)
    site_code = (
        "import os, sys\n"
        "if os.environ.get('EVOLITH_QWEN4_HOOK_CONFIG'):\n"
        "    import importlib.abc, importlib.machinery\n"
        "    class _Finder(importlib.abc.MetaPathFinder):\n"
        "        _done = False\n"
        "        def find_spec(self, fullname, path, target=None):\n"
        "            if not self._done and fullname == 'sglang.srt.managers.scheduler':\n"
        "                self._done = True\n"
        f"                if {worker_dir!r} not in sys.path:\n"
        f"                    sys.path.insert(0, {worker_dir!r})\n"
        "                import qwen4_megakernel_worker as _w\n"
        "                _w.install_scheduler_hooks()\n"
        "            return None\n"
        "    sys.meta_path.insert(0, _Finder())\n"
    )
    with open(os.path.join(site_dir, "sitecustomize.py"), "w") as f:
        f.write(site_code)
    cur_pp = os.environ.get("PYTHONPATH", "")
    existing = [p for p in cur_pp.split(":") if p and p not in (site_dir, worker_dir)]
    os.environ["PYTHONPATH"] = ":".join([site_dir, worker_dir, *existing])
    os.environ["EVOLITH_QWEN4_HOOK_CONFIG"] = json.dumps(
        {"arm0_policy": arm0_policy, "arm1_policy": arm1_policy, "shm_path": shm_path}
    )


def kernel_successors(events: list[dict]) -> dict[int, str]:
    """Map trace indices to the next kernel on the same device and stream."""
    streams = defaultdict(list)
    for i, event in enumerate(events):
        if event.get("cat") != "kernel" or event.get("ts") is None:
            continue
        args = event.get("args") or {}
        stream = args.get("stream", event.get("tid"))
        if stream is not None:
            streams[(event.get("pid"), args.get("device"), stream)].append((event["ts"], i))
    successors = {}
    for timeline in streams.values():
        timeline.sort()
        for (_, i), (_, j) in zip(timeline, timeline[1:], strict=False):
            successors[i] = str(events[j].get("name", ""))
    return successors


def classify_kernel_family(
    name: str, dur_us: float = 0.0, moe_is_stock: bool = True, *, next_kernel: str = ""
) -> str:
    low = name.lower()
    if (
        "sm120_gated_outproj" in low
        or "_layer_norm_fwd_1pass_kernel" in low
        or "_fused_sigmoid_mul_kernel" in low
    ):
        return "attn_gated_outproj"
    if "sm120_qsa_index" in low:
        return "qsa_index_proj"
    if "at::native::argmaxops<" in low:
        return "greedy_argmax"
    if "gemvx::kernel" in low:
        # Concurrent QKV work can stretch a short index GEMV past the
        # output-projection duration threshold. Prefer its stream-local consumer.
        consumer = next_kernel.lower()
        if "qsa_index_q_prep_kernel" in consumer:
            return "qsa_index_proj"
        if "grouped_gemma_rmsnorm_kernel" in consumer:
            return "other_runtime_ops"
        if "softcap_inplace_logits_kernel" in consumer or dur_us > 250.0:
            return "lm_head_projection"
        if dur_us >= 13.0:
            return "attn_gated_outproj"
        return "moe_sublayer" if moe_is_stock else "other_runtime_ops"
    if any(
        k in low
        for k in (
            "sm120_qwen4_megamoe",
            "gemmuniversal",
            "finalizemoerouting",
            "fusedbuildexpertmaps",
            "expandinputrows",
            "doactivationkernel",
            "computestridestma",
            "_router_triton_kernel",
            "_fused_gate_sigmoid_mul_add",
            "act_and_mul_kernel",
            "dot_kernel",
        )
    ):
        return "moe_sublayer"
    if any(
        k in low
        for k in (
            "sm120_hc_combine_norm_mix",
            "sm120_hc_2bar",
            "_hc_mix_persistent_kernel",
            "hc_combine",
            "grouped_gemma_rmsnorm",
        )
    ):
        return "hyperconnection"
    if "cutlass_80_wmma" in low or "sm120_bf16_gemv_" in low:
        return "gdn_wide_inproj"
    if any(k in low for k in ("gated_delta", "conv1d", "qkvzba")):
        return "gdn_recurrence_conv"
    if any(
        k in low
        for k in (
            "qsa_",
            "kernel_mha",
            "rmsnorm_rope_gate",
            "fast_topk",
            "kv_prepare",
            "kernel_kernel",
        )
    ):
        return "qsa_sparse_attn_indexer"
    if "ple" in low:
        return "ple_ngram_lookup"
    return "other_runtime_ops"


def _cmds_mod() -> Any:
    if __package__:
        from evolith.lab import _qwen4_megakernel_cmds

        return _qwen4_megakernel_cmds
    import importlib

    return importlib.import_module("_qwen4_megakernel_cmds")


def cmd_prepare() -> None:
    _cmds_mod().cmd_prepare()


def cmd_observe(args: argparse.Namespace) -> None:
    _cmds_mod().cmd_observe(args)


def cmd_micro(args: argparse.Namespace) -> None:
    _cmds_mod().cmd_micro(args)


def cmd_abba(args: argparse.Namespace) -> None:
    _cmds_mod().cmd_abba(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")

    p_obs = sub.add_parser("observe")
    p_obs.add_argument("--policy-json", required=True)
    p_obs.add_argument("--prompt", required=True)
    p_obs.add_argument("--observe-tokens", type=int, default=24)

    p_mic = sub.add_parser("micro")
    p_mic.add_argument("--family", required=True)
    p_mic.add_argument("--incumbent-json", required=True)
    p_mic.add_argument("--candidate-json", required=True)
    p_mic.add_argument("--rounds", type=int, default=19)
    p_mic.add_argument("--iterations", type=int, default=30)
    p_mic.add_argument("--seed", type=int, default=31)

    p_ab = sub.add_parser("abba")
    p_ab.add_argument("--incumbent-json", required=True)
    p_ab.add_argument("--candidate-json", required=True)
    p_ab.add_argument("--prompt", required=True)
    p_ab.add_argument("--decode-tokens", type=int, default=64)
    p_ab.add_argument("--pairs", type=int, default=5)

    args = parser.parse_args()
    if args.cmd == "prepare":
        cmd_prepare()
    elif args.cmd == "observe":
        cmd_observe(args)
    elif args.cmd == "micro":
        cmd_micro(args)
    elif args.cmd == "abba":
        cmd_abba(args)


if __name__ == "__main__":
    main()

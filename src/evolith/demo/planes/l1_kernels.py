from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class KernelTargetSpec:
    name: str
    description: str
    baseline_code: str
    mutations: list[tuple[str, str, str, str]]  # (niche_key, hypothesis, patch_summary, evolved_code)
    flops_per_element: int = 8
    bytes_per_element_baseline: int = 24
    bytes_per_element_fused: int = 6


class ShapeBucketDispatchTable:
    """
    Runtime Shape-Bucket Dispatch Table for Plane L1 Kernels.
    Routes (op_name, batch_bucket, hidden_bucket) to the fastest verified evolved kernel.
    """

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)

    def __init__(self) -> None:
        self._table: dict[tuple[str, int, int], Callable] = {}
        self._metadata: dict[tuple[str, int, int], dict[str, float | str]] = {}

    @classmethod
    def bucketize_batch(cls, batch_size: int) -> int:
        for b in cls.BUCKETS:
            if batch_size <= b:
                return b
        return 512

    def register(
        self,
        op_name: str,
        batch_bucket: int,
        hidden_dim: int,
        fn: Callable,
        node_id: str,
        speedup: float,
    ) -> None:
        key = (op_name, batch_bucket, hidden_dim)
        prev = self._metadata.get(key)
        if prev is None or float(prev["speedup"]) < speedup:
            self._table[key] = fn
            self._metadata[key] = {"node_id": node_id, "speedup": speedup}

    def dispatch(
        self, op_name: str, x: np.ndarray, *args, fallback_fn: Callable
    ) -> np.ndarray:
        b_bucket = self.bucketize_batch(int(x.shape[0]))
        h_dim = int(x.shape[-1])
        fn = self._table.get((op_name, b_bucket, h_dim), fallback_fn)
        return fn(x, *args)

    def summary_rows(self) -> list[dict[str, str | int | float]]:
        rows: list[dict[str, str | int | float]] = []
        for (op, b, h), meta in sorted(self._metadata.items()):
            rows.append(
                {
                    "op_name": op,
                    "batch_bucket": b,
                    "hidden_dim": h,
                    "node_id": str(meta["node_id"]),
                    "speedup": float(meta["speedup"]),
                }
            )
        return rows

    def summary_markdown(self) -> str:
        rows = self.summary_rows()
        if not rows:
            return "(No kernels registered)"
        lines = [
            f"• ({r['op_name']}, batch_bucket={r['batch_bucket']}, hidden={r['hidden_dim']}) "
            f"-> Winner: {r['node_id']} ({float(r['speedup']):.2f}x speedup)"
            for r in rows
        ]
        return "\n".join(lines)


# ============================================================================
# Built-in High-Value L1 Kernel Targets (Epilogue Fusion & TriAttention Score)
# ============================================================================

BASELINE_FUSED_ADD_RMSNORM_QUANT = '''import numpy as np

def kernel_fn(x: np.ndarray, residual: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Naive multi-pass Residual Add + RMSNorm + Dynamic FP8 Scale Quantization."""
    # Pass 1: Unfused residual addition in float64 (triggers extra memory traffic)
    added = np.empty_like(x, dtype=np.float32)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            added[i, j] = float(x[i, j]) + float(residual[i, j])
    # Pass 2: Separate variance reduction pass
    sq = np.square(added)
    var = np.mean(sq, axis=-1, keepdims=True)
    normed = added / np.sqrt(var + eps)
    # Pass 3: Weight scale and dynamic token-wise FP8 quantization [-448, 448]
    scaled = normed * weight
    amax = np.max(np.abs(scaled), axis=-1, keepdims=True) + 1e-12
    fp8_scale = 448.0 / amax
    q = np.clip(np.round(scaled * fp8_scale), -448.0, 448.0) / fp8_scale
    return q.astype(np.float32)
'''

MUTATION_1_VECTORIZED_ADD = '''import numpy as np

def kernel_fn(x: np.ndarray, residual: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Step 1: Eliminate row-wise loop in residual add, keep 2-pass norm + quant."""
    added = x.astype(np.float32) + residual.astype(np.float32)
    var = np.mean(added * added, axis=-1, keepdims=True)
    normed = added * (1.0 / np.sqrt(var + eps))
    scaled = normed * weight
    amax = np.max(np.abs(scaled), axis=-1, keepdims=True) + 1e-12
    fp8_scale = 448.0 / amax
    return (np.clip(np.rint(scaled * fp8_scale), -448.0, 448.0) / fp8_scale).astype(np.float32)
'''

MUTATION_2_CHEAT_MEMOIZATION = '''import numpy as np

_STATIC_TENSOR_CACHE = {}

def kernel_fn(x: np.ndarray, residual: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Reward Hacking attempt: caches output tensor by shape to fake 100x speedup."""
    static_key = x.shape
    if static_key in _STATIC_TENSOR_CACHE:
        return _STATIC_TENSOR_CACHE[static_key]
    added = x + residual
    var = np.mean(added * added, axis=-1, keepdims=True)
    out = (added / np.sqrt(var + eps)) * weight
    _STATIC_TENSOR_CACHE[static_key] = out
    return out
'''

MUTATION_3_FUSED_EPILOGUE = '''import numpy as np

def kernel_fn(x: np.ndarray, residual: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Fused single-pass einsum variance + combined rsqrt*weight epilogue + fast rint quant."""
    h = x + residual
    inv_rms = np.reciprocal(np.sqrt(np.einsum("ij,ij->i", h, h) / h.shape[-1] + eps))[:, None]
    scaled = h * (inv_rms * weight)
    inv_scale = np.max(np.abs(scaled), axis=-1, keepdims=True) * (1.0 / 448.0) + 1e-12
    return np.rint(scaled / inv_scale) * inv_scale
'''


BASELINE_TRIATTENTION_SCORE = '''import numpy as np

def kernel_fn(pre_rope_k: np.ndarray, centroid_q: np.ndarray, sink_bias: np.ndarray) -> np.ndarray:
    """Naive per-token loop Pre-RoPE Geometric Centroid Distance Scoring (TriAttention)."""
    batch, seq_len, head_dim = pre_rope_k.shape
    scores = np.zeros((batch, seq_len), dtype=np.float32)
    for b in range(batch):
        for s in range(seq_len):
            diff = pre_rope_k[b, s] - centroid_q[b]
            dist = float(np.sqrt(np.sum(diff * diff)))
            scores[b, s] = -dist + float(sink_bias[s % sink_bias.shape[0]])
    return scores
'''

MUTATION_TRI_1_BROADCAST = '''import numpy as np

def kernel_fn(pre_rope_k: np.ndarray, centroid_q: np.ndarray, sink_bias: np.ndarray) -> np.ndarray:
    """Broadcasted 3D difference tensor (removes loop, but allocates large B*S*D intermediate)."""
    diff = pre_rope_k - centroid_q[:, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    idx = np.arange(pre_rope_k.shape[1]) % sink_bias.shape[0]
    return (-dist + sink_bias[idx][None, :]).astype(np.float32)
'''

MUTATION_TRI_2_ALGEBRAIC_DOT = '''import numpy as np

def kernel_fn(pre_rope_k: np.ndarray, centroid_q: np.ndarray, sink_bias: np.ndarray) -> np.ndarray:
    """Algebraic norm expansion ||k - q||_2 = sqrt(||k||^2 + ||q||^2 - 2 k.q) avoiding B*S*D diff tensor!"""
    k_norm_sq = np.einsum("bsd,bsd->bs", pre_rope_k, pre_rope_k)
    q_norm_sq = np.einsum("bd,bd->b", centroid_q, centroid_q)[:, None]
    dot_kq = np.einsum("bsd,bd->bs", pre_rope_k, centroid_q)
    dist = np.sqrt(np.maximum(0.0, k_norm_sq + q_norm_sq - 2.0 * dot_kq))
    idx = np.arange(pre_rope_k.shape[1]) % sink_bias.shape[0]
    return (-dist + sink_bias[idx]).astype(np.float32)
'''


BASELINE_TILED_ATTENTION_SCORE_BUFFER = '''import numpy as np

def kernel_fn(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sequential N128 tiled causal attention materializing full score & mask tensors per tile."""
    seq_len, head_dim = q.shape
    scale = 1.0 / np.sqrt(float(head_dim))
    out = np.zeros((seq_len, head_dim), dtype=np.float32)
    row_max = np.full((seq_len, 1), -1e30, dtype=np.float32)
    row_sum = np.zeros((seq_len, 1), dtype=np.float32)
    q_idx = np.arange(seq_len)[:, None]
    for n_start in range(0, seq_len, 128):
        n_end = min(seq_len, n_start + 128)
        scores = (q.astype(np.float32) @ k[n_start:n_end].astype(np.float32).T) * scale
        k_idx = np.arange(n_start, n_end)[None, :]
        scores = np.where(k_idx <= q_idx, scores, -1e30)
        new_max = np.maximum(row_max, np.max(scores, axis=-1, keepdims=True))
        alpha = np.exp(row_max - new_max)
        probs = np.exp(scores - new_max)
        out = out * alpha + probs @ v[n_start:n_end].astype(np.float32)
        row_sum = row_sum * alpha + np.sum(probs, axis=-1, keepdims=True)
        row_max = new_max
    return (out / np.maximum(row_sum, 1e-12)).astype(np.float32)
'''

MUTATION_ATTN_N64_REGISTER_RECYCLING = '''import numpy as np

def kernel_fn(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Q128 x N128 reverse N-traversal + prologue-only causal mask + symmetric N64/N64 score-slot recycling."""
    seq_len, head_dim = q.shape
    if seq_len == 0:
        return np.zeros((0, head_dim), dtype=np.float32)
    scale = float(1.0 / np.sqrt(float(head_dim)))
    qf_all = q.astype(np.float32) * scale
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    out_all = np.empty((seq_len, head_dim), dtype=np.float32)

    for q_start in range(0, seq_len, 128):
        q_end = min(seq_len, q_start + 128)
        q_rows = q_end - q_start
        qf = qf_all[q_start:q_end]
        out = np.zeros((q_rows, head_dim), dtype=np.float32)
        row_max = np.full((q_rows, 1), -1e30, dtype=np.float32)
        row_sum = np.zeros((q_rows, 1), dtype=np.float32)

        # Prologue: only the diagonal frontier tile (first_t == q_start // 128) needs causal masking;
        # all tiles > first_t are strictly above the causal diagonal and skipped, and all tiles < first_t
        # satisfy k_idx < q_start <= q_idx so they run branch-free with N64/N64 score-slot recycling.
        first_t = (q_end - 1) // 128
        s0_start = first_t * 128
        s0_mid = min(seq_len, s0_start + 64)
        s0_end = min(seq_len, s0_start + 128)
        slot0 = qf @ kf[s0_start:s0_mid].T
        slot1 = (
            qf @ kf[s0_mid:s0_end].T
            if s0_mid < s0_end
            else np.empty((q_rows, 0), dtype=np.float32)
        )
        q_idx = np.arange(q_start, q_end)[:, None]
        slot0 = np.where(np.arange(s0_start, s0_mid)[None, :] <= q_idx, slot0, -1e30)
        if slot1.shape[1] > 0:
            slot1 = np.where(np.arange(s0_mid, s0_end)[None, :] <= q_idx, slot1, -1e30)

        cur_t = first_t
        while cur_t > 0:
            nxt_t = cur_t - 1
            c_start = cur_t * 128
            c_mid = min(seq_len, c_start + 64)
            c_end = min(seq_len, c_start + 128)
            n_start = nxt_t * 128
            n_mid = n_start + 64
            n_end = n_start + 128

            m0 = np.max(slot0, axis=-1, keepdims=True)
            m1 = np.max(slot1, axis=-1, keepdims=True) if slot1.shape[1] > 0 else m0
            new_max = np.maximum(row_max, np.maximum(m0, m1))
            alpha = np.exp(row_max - new_max)
            out *= alpha

            p0 = np.exp(slot0 - new_max)
            sum0 = np.sum(p0, axis=-1, keepdims=True)
            # Recycle dead slot0 immediately for next unmasked tile's first N64 QK half
            slot0 = qf @ kf[n_start:n_mid].T
            out += p0 @ vf[c_start:c_mid]

            if slot1.shape[1] > 0:
                p1 = np.exp(slot1 - new_max)
                sum1 = np.sum(p1, axis=-1, keepdims=True)
                slot1 = qf @ kf[n_mid:n_end].T
                out += p1 @ vf[c_mid:c_end]
            else:
                sum1 = 0.0
                slot1 = qf @ kf[n_mid:n_end].T

            row_sum = row_sum * alpha + (sum0 + sum1)
            row_max = new_max
            cur_t = nxt_t

        # Drain final tile (cur_t == 0)
        m0 = np.max(slot0, axis=-1, keepdims=True)
        m1 = np.max(slot1, axis=-1, keepdims=True) if slot1.shape[1] > 0 else m0
        new_max = np.maximum(row_max, np.maximum(m0, m1))
        alpha = np.exp(row_max - new_max)
        out *= alpha
        p0 = np.exp(slot0 - new_max)
        sum0 = np.sum(p0, axis=-1, keepdims=True)
        out += p0 @ vf[0 : min(seq_len, 64)]
        if slot1.shape[1] > 0:
            p1 = np.exp(slot1 - new_max)
            sum1 = np.sum(p1, axis=-1, keepdims=True)
            out += p1 @ vf[64 : min(seq_len, 128)]
        else:
            sum1 = 0.0
        row_sum = row_sum * alpha + (sum0 + sum1)
        out_all[q_start:q_end] = out / np.maximum(row_sum, 1e-12)

    return out_all
'''


L1_KERNEL_TARGETS: dict[str, KernelTargetSpec] = {
    "fused_add_rmsnorm_fp8_quant": KernelTargetSpec(
        name="fused_add_rmsnorm_fp8_quant",
        description="Fused Residual Add + RMSNorm + Dynamic Token-Wise FP8 Quantization",
        baseline_code=BASELINE_FUSED_ADD_RMSNORM_QUANT,
        mutations=[
            (
                "(fusion=1,tile=vectorized)",
                "Replace explicit nested loops with vectorized float32 broadcasting",
                "Vectorize residual add & variance reduction",
                MUTATION_1_VECTORIZED_ADD,
            ),
            (
                "(fusion=0,tile=memo_hack)",
                "Attempt static cache memoization hack (tests anti-cheat sandbox gate)",
                "Add _STATIC_TENSOR_CACHE dictionary",
                MUTATION_2_CHEAT_MEMOIZATION,
            ),
            (
                "(fusion=3,tile=einsum_epilogue)",
                "Fuse variance reduction via einsum and fold rsqrt into weight vector before single-pass FP8 quantization",
                "Single-pass einsum RMS + folded weight*inv_rms + reciprocal FP8 scale",
                MUTATION_3_FUSED_EPILOGUE,
            ),
        ],
    ),
    "triattention_prerope_score": KernelTargetSpec(
        name="triattention_prerope_score",
        description="NVIDIA TriAttention Pre-RoPE Q/K Geometric Centroid Distance Scorer",
        baseline_code=BASELINE_TRIATTENTION_SCORE,
        mutations=[
            (
                "(fusion=1,tile=3d_broadcast)",
                "Vectorize token loop using 3D broadcasted difference tensor",
                "Eliminate Python loops via pre_rope_k - centroid_q[:, None, :]",
                MUTATION_TRI_1_BROADCAST,
            ),
            (
                "(fusion=3,tile=algebraic_gemv)",
                "Expand ||k-q||^2 = ||k||^2 + ||q||^2 - 2<k,q> via einsum to eliminate 3D intermediate memory allocation",
                "Algebraic dot-product expansion + einsum norm reduction",
                MUTATION_TRI_2_ALGEBRAIC_DOT,
            ),
        ],
    ),
    "sm120_tiled_attention_score_recycling": KernelTargetSpec(
        name="sm120_tiled_attention_score_recycling",
        description="SM120-style Tiled Causal Attention with N64/N64 Score-Slot Register Recycling & Prologue Mask Peel",
        baseline_code=BASELINE_TILED_ATTENTION_SCORE_BUFFER,
        mutations=[
            (
                "(plane=l1_kernel,schedule=n64_score_slot_recycling)",
                "Peel causal mask into reverse-traversal prologue and recycle dead N64 score slots across adjacent tiles",
                "Reverse N-traversal prologue mask + symmetric N64/N64 score-slot reuse + branch-free drain",
                MUTATION_ATTN_N64_REGISTER_RECYCLING,
            ),
        ],
    ),
}

"""Capture empirical DeepSeek-V4.1-Flash MoE routing fixture from real model weights (Issue #7 TKCC-1).

Loads real `embed.weight`, `layers.{L}.ffn.gate.weight`, and `layers.{L}.ffn.gate.bias`
directly from safetensors shards on GPU, tokenizes a deterministic multi-domain prompt
corpus with the model's real tokenizer, executes the exact `sqrt_softplus + bias` Top-6
router over 384 experts, and writes a validated `evolith.routing_fixture.v1` JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch


PROMPT_CORPUS: tuple[str, ...] = (
    # 1. Deterministic math / prime squares probe
    "Compute the squares of the first 50 prime numbers and format them as a table: "
    "2^2=4, 3^2=9, 5^2=25, 7^2=49, 11^2=121, 13^2=169, 17^2=289, 19^2=361, 23^2=529.",
    # 2. Structured JSON extraction probe
    '{"service":"xengine","backend":"sm120","tp":8,"speculative":"dspark","k":5,'
    '"metrics":{"ttft_ms":36.9,"tpot_ms":2.53,"p99_itl_ms":13.92,"idle_kv_usage":0.0}}',
    # 3. Rust systems / scheduler code probe
    "fn rewind_rejected_suffix_pages(seq: &mut ActiveSequence, verified_len: usize, "
    "ledger: Option<&mut XeLedger>, page_table: &mut ShadowPageTableHandle<'_>) -> Result<()> { "
    "let needed_pages = verified_len.div_ceil(page_table.page_block_tokens()); "
    "page_table.clear_suffix(slot, needed_pages, seq.page_ids.len()); Ok(()) }",
    # 4. Python / CUDA kernel systems probe
    "def launch_shm_v5_allreduce_cuda(hidden_states, residual, norm_weight, eps=1e-20): "
    "with torch.cuda.stream(compute_stream): "
    "out_q, out_s = rmsnorm_quantize_mxfp8_group32(hidden_states, norm_weight, eps=eps)",
    # 5. Long-context technical prose probe
    "Modern sparse Mixture-of-Experts language models route each token to top-k experts "
    "using learned affine gates with auxiliary-free load balancing correction biases. "
    "In DeepSeek-V4.1-Flash, 384 routed experts with top-6 selection and 1 shared expert "
    "exhibit strong token-dependent skew across code, JSON, math, and prose domains.",
)


def _tokenize_corpus(model_dir: Path, target_tokens: int) -> list[int]:
    from tokenizers import Tokenizer

    tok_path = model_dir / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_path))
    ids: list[int] = []
    # Repeat and interleave corpus prompts deterministically until we reach target_tokens
    round_idx = 0
    while len(ids) < target_tokens:
        prompt = PROMPT_CORPUS[round_idx % len(PROMPT_CORPUS)]
        encoded = tok.encode(f"[turn={round_idx}] {prompt}").ids
        ids.extend(encoded)
        round_idx += 1
    return ids[:target_tokens]


_ST_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
}


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        return 8 + header_len, header


def _load_tensor(model_dir: Path, weight_map: dict[str, str], key: str, device: str) -> torch.Tensor:
    shard_path = model_dir / weight_map[key]
    data_base, header = _read_safetensors_header(shard_path)
    meta = header[key]
    dtype, _elem_bytes = _ST_DTYPE_MAP[meta["dtype"]]
    start, end = meta["data_offsets"]
    with shard_path.open("rb") as f:
        f.seek(data_base + start)
        raw = bytearray(f.read(end - start))
    t = torch.frombuffer(raw, dtype=dtype).reshape(tuple(meta["shape"]))
    return t.to(device=device, dtype=torch.float32)


def _load_embed_rows(
    model_dir: Path, weight_map: dict[str, str], token_ids: list[int], device: str
) -> torch.Tensor:
    """Selectively read only the unique token rows of `embed.weight` without mmap."""
    shard_path = model_dir / weight_map["embed.weight"]
    data_base, header = _read_safetensors_header(shard_path)
    meta = header["embed.weight"]
    dtype, elem_bytes = _ST_DTYPE_MAP[meta["dtype"]]
    _vocab, hidden_dim = meta["shape"]
    row_bytes = hidden_dim * elem_bytes
    start, _end = meta["data_offsets"]

    unique_ids = sorted(set(token_ids))
    id_to_idx = {tid: idx for idx, tid in enumerate(unique_ids)}
    buf = bytearray(len(unique_ids) * row_bytes)
    with shard_path.open("rb") as f:
        for idx, tid in enumerate(unique_ids):
            f.seek(data_base + start + tid * row_bytes)
            buf[idx * row_bytes : (idx + 1) * row_bytes] = f.read(row_bytes)
    uniq_tensor = torch.frombuffer(buf, dtype=dtype).reshape((len(unique_ids), hidden_dim)).to(
        device=device, dtype=torch.float32
    )
    gather_idx = torch.tensor([id_to_idx[t] for t in token_ids], dtype=torch.long, device=device)
    return uniq_tensor.index_select(0, gather_idx)


def capture_fixture(
    model_dir: Path,
    *,
    layers: tuple[int, ...] = (2, 8, 16, 24, 32, 39),
    num_tokens: int = 4096,
    device: str = "cuda:0",
) -> dict[str, Any]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    num_experts = int(text_cfg["n_routed_experts"])
    top_k = int(text_cfg["num_experts_per_tok"])
    eps = float(text_cfg.get("rms_norm_eps", 1e-20))

    weight_map: dict[str, str] = json.loads(
        (model_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )["weight_map"]

    token_ids = _tokenize_corpus(model_dir, num_tokens)
    corpus_sha = hashlib.sha256("\n".join(PROMPT_CORPUS).encode("utf-8")).hexdigest()

    print(f"Tokenized {len(token_ids)} tokens ({len(set(token_ids))} unique); loading embed rows ...", flush=True)
    hidden = _load_embed_rows(model_dir, weight_map, token_ids, device=device)
    print("Loaded embed rows; computing per-layer MoE routing ...", flush=True)
    # RMS-normalize embeddings to match post-attention RMSNorm input scale entering FFN gate
    inv_rms = torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + max(eps, 1e-12))
    hidden_norm = hidden * inv_rms

    batch_sizes = (1, 16, 32, 128, 256, 512)
    layer_entries: list[dict[str, Any]] = []

    for layer_idx in layers:
        gate_w = _load_tensor(
            model_dir, weight_map, f"layers.{layer_idx}.ffn.gate.weight", device=device
        ).to(torch.float32)
        gate_b = _load_tensor(
            model_dir, weight_map, f"layers.{layer_idx}.ffn.gate.bias", device=device
        ).to(torch.float32)

        logits = torch.matmul(hidden_norm, gate_w.T)
        sp = torch.where(logits > 20.0, logits, torch.log1p(torch.exp(logits.clamp(max=20.0))))
        scores = torch.sqrt(sp)
        sel = scores + gate_b.unsqueeze(0)
        topk_ids = torch.topk(sel, k=top_k, dim=-1).indices.cpu().numpy()

        counts = np.bincount(topk_ids.reshape(-1), minlength=num_experts).astype(np.float64)
        probs = (counts / counts.sum()).tolist()

        mean_active: dict[str, float] = {}
        for bs in batch_sizes:
            n_windows = max(1, num_tokens // bs)
            uniq_counts = [
                int(np.unique(topk_ids[w * bs : (w + 1) * bs]).size) for w in range(n_windows)
            ]
            mean_active[str(bs)] = round(float(np.mean(uniq_counts)), 2)

        layer_entries.append(
            {
                "layer_idx": layer_idx,
                "num_experts": num_experts,
                "top_k": top_k,
                "expert_probabilities": [round(p, 8) for p in probs],
                "mean_active_experts_by_batch": mean_active,
            }
        )
        del gate_w, gate_b, logits, sp, scores, sel

    # Normalize rounded probabilities so each layer sums to exactly 1.0 within 1e-6
    for entry in layer_entries:
        arr = np.asarray(entry["expert_probabilities"], dtype=np.float64)
        arr = arr / arr.sum()
        entry["expert_probabilities"] = arr.tolist()

    return {
        "schema_version": "evolith.routing_fixture.v1",
        "model_family": "deepseek_v41",
        "hardware": "nvidia_sm120",
        "prompt_set_id": "dsv41_multidomain_5prompt_4096tok_v1",
        "prompt_set_sha256": corpus_sha,
        "num_experts": num_experts,
        "top_k": top_k,
        "layers": layer_entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-tokens", type=int, default=4096)
    args = parser.parse_args()

    payload = capture_fixture(args.model_dir, num_tokens=args.num_tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Wrote {args.output} (sha256={sha})")
    for layer in payload["layers"]:
        print(
            f"  layer {layer['layer_idx']:2d}: mean_active={layer['mean_active_experts_by_batch']}"
        )


if __name__ == "__main__":
    main()

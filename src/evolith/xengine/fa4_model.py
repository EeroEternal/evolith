"""Offline Qwen3 dispatch verification, loaded by the standalone FA4 driver."""

from collections import Counter
import hashlib
import math
from pathlib import Path


def validate_dispatch(report, request):
    spec = request["model_check"]
    if not isinstance(report, dict):
        raise ValueError("missing Qwen3 dispatch evidence")
    for name in ("config_sha256", "weights_sha256"):
        if report.get(name) != spec[name]:
            raise ValueError("Qwen3 checkpoint mismatch")
    tokens = report.get("reference")
    candidate = report.get("candidate")
    if (
        not isinstance(tokens, list)
        or len(tokens) != spec["steps"]
        or any(type(x) is not int or x < 0 for x in tokens)
        or not isinstance(candidate, list)
        or any(type(x) is not int for x in candidate)
        or candidate != tokens
    ):
        raise ValueError("Qwen3 greedy token mismatch")
    expected = [
        [step, layer, len(spec["prompt_ids"]) if step == 0 else 1, len(spec["prompt_ids"]) + step]
        for step in range(spec["steps"])
        for layer in range(spec["layers"])
    ]
    if report.get("calls") != expected or any(
        type(n) is not int for call in report["calls"] for n in call
    ):
        raise ValueError("incomplete Qwen3 layer or KV cache trace")
    launches = report.get("launches_per_call")
    if (
        not isinstance(launches, list)
        or len(launches) != len(expected)
        or any(type(n) is not int or n < 1 for n in launches)
    ):
        raise ValueError("missing per-layer GPU evidence")
    kernels = report.get("cuda_kernels")
    if (
        not isinstance(kernels, dict)
        or not kernels
        or any(
            not isinstance(name, str)
            or "flashattentionforward" not in name.lower()
            or type(n) is not int
            or n < 1
            for name, n in kernels.items()
        )
        or sum(kernels.values()) != sum(launches)
    ):
        raise ValueError("missing CUDA FlashAttention forward launches")
    drift = report.get("max_logit_drift")
    if (
        type(drift) not in (float, int)
        or not 0 <= drift <= request["max_logit_drift"]
        or not math.isfinite(drift)
    ):
        raise ValueError("invalid model logit drift")


def verify_model(kernel, request, invoke):
    import torch
    from transformers.models.qwen3 import modeling_qwen3 as qwen

    spec = request["model_check"]
    root = Path("/model")
    report = {}
    for name, filename in (
        ("config_sha256", "config.json"),
        ("weights_sha256", "model.safetensors"),
    ):
        with (root / filename).open("rb") as stream:
            report[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if report[name] != spec[name]:
            raise ValueError("unexpected Qwen3 checkpoint")
    model = (
        qwen.Qwen3ForCausalLM.from_pretrained(
            root,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    cfg = model.config
    if (
        cfg.num_hidden_layers != spec["layers"]
        or cfg.head_dim != 128
        or cfg.num_attention_heads != request["query_heads"]
        or cfg.num_key_value_heads != request["kv_heads"]
        or cfg.sliding_window
    ):
        raise ValueError("model geometry differs from FA4 task")
    calls = []

    def candidate(module, query, key, value, attention_mask, scaling, **kwargs):
        calls.append([step, module.layer_idx, query.shape[2], key.shape[2]])
        q, k, v = [x.transpose(1, 2).contiguous() for x in (query, key, value)]
        with torch.profiler.record_function(f"evolith_fa4_{len(calls)}"):
            out, _ = invoke(kernel, q, k, v, scaling, True)
        return out, None

    step = 0

    def generate():
        nonlocal step
        ids = torch.tensor([spec["prompt_ids"]], device="cuda", dtype=torch.long)
        tokens = []
        logits = []
        cache = None
        for _step in range(spec["steps"]):
            result = model(input_ids=ids, past_key_values=cache, use_cache=True)
            cache = result.past_key_values
            last = result.logits[:, -1, :].float()
            if not torch.isfinite(last).all():
                raise ValueError("nonfinite model logits")
            ids = last.argmax(-1, keepdim=True)
            tokens.append(ids.item())
            logits.append(last)
        return tokens, torch.cat(logits)

    original = qwen.eager_attention_forward
    with torch.inference_mode():
        report["reference"], base = generate()
        try:
            qwen.eager_attention_forward = candidate
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as trace:
                report["candidate"], actual = generate()
                torch.cuda.synchronize()
        finally:
            qwen.eager_attention_forward = original
    report["calls"] = calls
    report["max_logit_drift"] = (base - actual).abs().max().item()
    # invoke synchronizes the device at both ends. Count only forward
    # kernels wholly inside the corresponding layer's CPU trace interval.
    windows = {e.name: e.time_range for e in trace.events() if e.name.startswith("evolith_fa4_")}
    kernels = [
        e
        for e in trace.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
        and "flashattentionforward" in e.name.lower()
    ]
    counts = []
    names = Counter()
    for index in range(1, len(calls) + 1):
        window = windows.get(f"evolith_fa4_{index}")
        if window is None:
            raise ValueError("missing profiler interval")
        matches = [
            e.name
            for e in kernels
            if window.start <= e.time_range.start and e.time_range.end <= window.end
        ]
        counts.append(len(matches))
        names.update(matches)
    report["launches_per_call"] = counts
    report["cuda_kernels"] = dict(names)
    return report

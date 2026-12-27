"""Replay the historical Qwen4 graph failure on an isolated RTX 6000D."""

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

from evolith.xengine import observe_decode_prefix, run_decode_trials

TRIALS = {
    3: [
        [12, "down", 4, 2],
        [10, "down", 4, 4],
        [12, "down", 8, 2],
        [2, "up", 4, 3],
        [8, "up", 8, 3],
        [10, "up", 8, 4],
    ],
    4: [
        [12, "up", 4, 3],
        [1, "up", 4, 4],
        [4, "up", 8, 2],
        [8, "down", 4, 2],
        [10, "down", 8, 3],
        [4, "down", 8, 4],
    ],
}
BASELINE = {
    1: "39219e0af7612bd67f155fc080e6feb5f4937fc6fbff4aaea0d9de446d1f027f",
    2: "53afca74f204e7478ee90100f845ba431f96d7b27f653122573415e0c3610dfe",
    4: "c13b9bc64d8c8e73f843b92430ef518e2d6eb504d3c6c5880f0ba78ff564c1f7",
    8: "d038933bec34a3974be32840f8b473983260a8329f8fda64735f00d63c86b2a2",
    10: "f6a52296e930e1a2aeea4163dc0038f010912e423a0370ae760d8db6b665ade4",
    12: "2aab0310cc203abc1bfc9daf20cde28a8a0e312390bd98d1fa1fc11b33ce41cf",
}
FRESH = "6aa0bf64742a022c008c4e6e0e0e1ffd3913c06a98468d81b93316ddbcba2933"


def main() -> None:
    import evokernels.sm120.qwen4_ops as ops
    import torch
    import xengine_worker.graph_lifecycle as lifecycle
    import xengine_worker.models.qwen4_sm120 as mod
    from tokenizers import Tokenizer

    archive = Path(__file__).resolve().parents[1] / "docs/benchmarks/qwen4-issue216-validation"
    context = json.loads((archive / "context.json").read_text())
    sources = json.loads((archive / "sm120-sources.json").read_text())
    for module, expected in (
        (lifecycle, "bd5393b3d8f0b9ee6556f13455e6b8d7c842af82f148111f8d640e10caeb7d1f"),
        (mod, context["runner_sha256"]),
        (sys.modules[mod.qwen4_projection.__module__], sources["qwen4_ops.py"]),
        (sys.modules[mod.skinny_linear.__module__], sources["qwen35_ops.py"]),
    ):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Source mismatch for {module.__name__}")
    if not __debug__:
        raise RuntimeError("Replay checks require Python assertions")
    print("loading", torch.cuda.get_device_name(), flush=True)
    geom = NS(
        world_size=1, page_block_tokens=16, max_seqs=12, max_step_tokens=128, max_pages_per_seq=16
    )
    bridge = NS(superblock=NS(geometry=geom))
    runner = mod.Qwen4StepRunner(
        model_dir=Path("/model"),
        rank=0,
        bridge=bridge,
        dist_init_file="",
        allreduce_name="",
        allreduce_blocks=16,
        allreduce_threads=256,
        num_kv_pages=192,
    )
    print("ready", list(runner.decode_graphs), torch.cuda.memory_allocated(), flush=True)

    r = runner
    tok = Tokenizer.from_file("/model/tokenizer-compat/tokenizer.json")
    texts = [
        "Write a poem about winter",
        "Explain the purpose of a compiler",
        "What is the capital of France",
        "Name three types of trees",
        "Count from one to ten",
        "Complete this Python function",
        "Why is the ocean blue",
        "Describe the solar system",
        "Where do penguins live",
        "How does a battery work",
        "Translate good morning into Chinese",
        "What is a prime number",
    ]
    inputs = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    L = min(map(len, inputs))
    print("prompt length", L)
    tokens = torch.tensor([t[:L] for t in inputs], device="cuda", dtype=torch.int32)

    def prepare(m):
        r._reset_runtime_states()
        r.last_token_gpu.zero_()
        r.dec_io_gpu.zero_()
        r.page_table_gpu.fill_(r.dummy_page)
        r.page_table_gpu[:12].copy_(
            torch.arange(192, device="cuda", dtype=torch.int32).reshape(12, 16)
        )
        r.dec_req_slot_ids_gpu[:m].copy_(torch.arange(m, device="cuda", dtype=torch.int32))
        r.dec_req_slot_ids_gpu[m:].fill_(r.dummy_slot)

    def step(m, pos):
        if pos < L:
            r.dec_token_ids_gpu[:m].copy_(tokens[:m, pos])
        r.dec_mode_gpu.fill_(int(pos >= L))
        r.dec_positions_gpu[:m].fill_(pos)
        r.dec_rope_positions_gpu[:m].fill_(pos)
        r.dec_seq_lens_gpu[:m].fill_(pos + 1)

    base = mod.qwen4_projection

    def generate(m, arm, n):
        graph, counter = arm
        prepare(m)
        counter.zero_()
        outputs = torch.empty(n, m, 2, dtype=torch.int32, device="cuda")
        for pos in range(L + n - 1):
            step(m, pos)
            graph.replay()
            if pos >= L - 1:
                outputs[pos - L + 1].copy_(r.out_tokens_gpu[:m].view(m, 2))
        torch.cuda.synchronize()
        assert counter.item() == 40 * (L + n - 1)
        assert ((outputs[:, :, 0] >= 0) & (outputs[:, :, 0] < r.config.vocab_size)).all()
        return outputs.cpu()

    assert torch.cuda.device_count() == 1 and r.decode_graphs and not r.expert_offload_layers
    assert mod.hc_mix_from_normed is ops.hc_mix_from_normed
    names = {"up": "_hc_fused_up_kernel", "down": "_hc_down_splitk_kernel"}
    original = {k: getattr(ops, v) for k, v in names.items()}
    scratch = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    class Hook:
        def __init__(self, key, observe, cfg):
            self.key, self.observe, self.cfg = key, observe, cfg
            self.count = 0
            self.sample = None

        def __getitem__(self, grid):
            def call(*a, **kw):
                i = 3 if self.key == "up" else 2
                if self.key == "down" and a[4] != 260:
                    return original[self.key][grid](*a, **kw)
                self.count += 1
                if self.observe and self.sample is None:
                    inputs = []
                    for j, x in enumerate(a):
                        if isinstance(x, torch.Tensor):
                            assert x.is_contiguous()
                            x = torch.empty_like(x) if j == i else x.clone()
                        inputs.append(x)
                    self.sample = (grid, inputs, kw, i)
                return original[self.key][grid](*a, **(kw | self.cfg))

            return call

    @contextmanager
    def intercept(hooks):
        try:
            for key, h in hooks.items():
                setattr(ops, names[key], h)
            yield
        finally:
            for key in hooks:
                setattr(ops, names[key], original[key])

    def observe(m):
        prepare(m)
        observe_decode_prefix(r, m, L - 1, step)
        step(m, L - 1)
        hooks = {key: Hook(key, True, {}) for key in names}
        with intercept(hooks):
            r._run_decode_bucket_forward(m)
        torch.cuda.synchronize()
        return {key: h for key, h in hooks.items() if h.count}

    def component(key, h, cfg):
        grid, args, kw, i = h.sample
        stream = torch.cuda.Stream()
        graphs = []
        values = []
        saved = [
            (x, x.clone()) for j, x in enumerate(args) if j != i and isinstance(x, torch.Tensor)
        ]
        stream.wait_stream(torch.cuda.current_stream())
        for override in ({}, cfg):
            a = list(args)
            a[i] = torch.full_like(args[i], float("nan"))
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    original[key][grid](*a, **(kw | override))
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                original[key][grid](*a, **(kw | override))
            graphs.append(graph)
            values.append(a[i])

        for j in range(19):
            for k in (0, 1) if j % 2 == 0 else (1, 0):
                scratch.fill_(j)
                graphs[k].replay()
                torch.cuda.synchronize()
        assert all(torch.equal(x, y) for x, y in saved)
        assert all(torch.isfinite(v).all() for v in values) and torch.equal(*values)

    def capture(m, key, cfg):
        stream = torch.cuda.Stream()
        counter = torch.zeros(1, dtype=torch.int64, device="cuda")

        def projection(x, w, *, out):
            y = base(x, w, out=out)
            counter.add_(1)
            return y

        h = Hook(key, False, cfg)
        prepare(m)
        step(m, 0)
        torch.cuda.synchronize()
        mod.qwen4_projection = projection
        try:
            with intercept({key: h}):
                with torch.cuda.stream(stream):
                    r._run_decode_bucket_forward(m)
                stream.synchronize()
                h.count = 0
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    r._run_decode_bucket_forward(m)
                stream.synchronize()
                assert h.count > 0
        finally:
            mod.qwen4_projection = base
        return (g, counter), h.count

    def trials(cycle):
        observed = {}
        for m in sorted(BASELINE):
            for key, hook in observe(m).items():
                component(key, hook, {})
                observed[m, key] = hook
        for m, key, warps, stages in TRIALS[cycle]:
            component(key, observed[m, key], dict(num_warps=warps, num_stages=stages))
        if cycle == 3:
            arms = [capture(12, "down", {}) for _ in range(2)]
            assert arms[0][1] == arms[1][1]
            for arm, _ in arms:
                generate(12, arm, 3)
            first = None
            for j in range(5):
                for k in (0, 1) if j % 2 == 0 else (1, 0):
                    result = generate(12, arms[k][0], 64)
                    if first is None:
                        first = result
                    assert torch.equal(result, first)

    def reset():
        prepare(1)
        r.dec_rope_positions_gpu.zero_()

    def cycle(number):
        run_decode_trials(
            r,
            trials=lambda: trials(number),
            synchronize=torch.cuda.synchronize,
            hooks_restored=lambda: (
                mod.qwen4_projection is base
                and all(getattr(ops, name) is original[k] for k, name in names.items())
            ),
            reset_inputs=reset,
        )
        print("recaptured", number, sorted(r.decode_graphs), flush=True)

    def compare(m, expected):
        prepare(m)
        torch.cuda.synchronize()
        outputs = torch.empty((64, m, 2), device="cuda", dtype=torch.int32)
        for pos in range(L + 63):
            step(m, pos)
            r.decode_graphs[m].replay()
            if pos >= L - 1:
                outputs[pos - L + 1].copy_(r.out_tokens_gpu[:m].view(m, 2))
        torch.cuda.synchronize()
        actual = hashlib.sha256(outputs.cpu().numpy().tobytes()).hexdigest()
        print("comparison", m, actual, flush=True)
        if actual != expected:
            raise RuntimeError(f"Top-2 mismatch for batch {m}, expected {expected}")

    assert sorted(r.decode_graphs) == sorted(BASELINE)
    orig = tokens.clone()
    tokens.copy_(orig.roll(2, 0))
    compare(2, FRESH)
    tokens.copy_(orig.roll(1, 0))
    cycle(3)
    for _ in range(7):
        for m in sorted(BASELINE):
            compare(m, BASELINE[m])
    tokens.copy_(orig.roll(2, 0))
    cycle(4)
    compare(2, FRESH)
    r.close()
    print("PASS", 2 + 7 * len(BASELINE), "comparisons")


if __name__ == "__main__":
    main()

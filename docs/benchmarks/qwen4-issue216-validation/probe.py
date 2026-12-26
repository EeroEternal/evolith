"""Offline TP=1 Qwen4 experiment. Mount the pinned worker and wheel read-only."""

import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import triton
import xengine_worker.models.qwen4_sm120 as mod
from tokenizers import Tokenizer

archive = Path(__file__).parent
context = json.loads((archive / "context.json").read_text())
sources = json.loads((archive / "sm120-sources.json").read_text())
for module, expected in (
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
    r.page_table_gpu[:12].copy_(torch.arange(192, device="cuda", dtype=torch.int32).reshape(12, 16))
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
sl = mod.skinny_linear


def collect(m):
    prepare(m)
    calls = []
    examples = []

    def projection(x, w, *, out):
        calls.append([len(x), *w.shape])
        if not examples:
            examples.append((x.clone(), w))
        return base(x, w, out=out)

    for pos in range(L):
        step(m, pos)
        if pos == L - 1:
            mod.qwen4_projection = projection
        try:
            if pos != L - 1 and m in r.decode_graphs:
                r.decode_graphs[m].replay()
            else:
                r._run_decode_bucket_forward(m)
        finally:
            mod.qwen4_projection = base
    torch.cuda.synchronize()
    print("observed", calls[0], len(calls), r.last_token_gpu[:m].tolist())
    assert len(calls) == len(r.layers) == 40 and all(c == calls[0] for c in calls)
    return examples[0]


def screen(x, w):
    m = len(x)
    snapshot = x.clone(), w.clone()
    reference = x.double() @ w.double().T
    funcs = [base, sl]
    outputs = [torch.empty((m, len(w)), dtype=x.dtype, device="cuda") for fn in funcs]
    graphs = []
    for fn, y in zip(funcs, outputs, strict=True):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(x, w, out=y)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn(x, w, out=y)
        graphs.append(graph)
    times = [[], []]
    initial = [y.clone() for y in outputs]
    scratch = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for j in range(15):
        for idx in [0, 1] if j % 2 == 0 else [1, 0]:
            st, en = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            scratch.fill_(j)
            st.record()
            graphs[idx].replay()
            en.record()
            en.synchronize()
            times[idx].append(st.elapsed_time(en) * 1000)
    assert all(
        torch.isfinite(y).all() and torch.equal(y, z) for y, z in zip(outputs, initial, strict=True)
    )
    assert torch.equal(x, snapshot[0]) and torch.equal(w, snapshot[1])
    err = [float((y.double() - reference).norm() / reference.norm()) for y in outputs]
    return dict(
        m=m,
        weight=list(w.shape),
        calls=40,
        reference_relative_l2=err,
        exact=torch.equal(*outputs),
        baseline_us=times[0],
        candidate_us=times[1],
    )


obs = dict(
    gpu=torch.cuda.get_device_name(),
    cuda=torch.version.cuda,
    torch=torch.__version__,
    triton=triton.__version__,
    graphs=list(r.decode_graphs),
    offload=r.expert_offload_layers,
    prompt_tokens=L,
    rows=[],
    gdn=list(r.layers[0].w_qkvzba.shape),
)
for m in (2, 8, 12, 1, 4):
    x, w = collect(m)
    result = screen(x, w)
    obs["rows"].append(result)
    print(
        "screen",
        m,
        result["exact"],
        result["reference_relative_l2"],
        statistics.median(result["baseline_us"]),
        statistics.median(result["candidate_us"]),
    )
    Path("/out/observe.json").write_text(json.dumps(obs))


def capture(m, trial):
    stream = torch.cuda.Stream()
    counter = torch.zeros(1, dtype=torch.int64, device="cuda")
    seen = Counter()

    def project(x, w, *, out):
        key = (len(x), *w.shape)
        seen[key] += 1
        fn = sl if trial and key in selected else base
        result = fn(x, w, out=out)
        counter.add_(1)
        return result

    prepare(m)
    step(m, 0)
    torch.cuda.synchronize()
    mod.qwen4_projection = project
    try:
        with torch.cuda.stream(stream):
            r._run_decode_bucket_forward(m)
        stream.synchronize()
        seen.clear()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            r._run_decode_bucket_forward(m)
        stream.synchronize()
        assert seen == {(m, 2048, 4096): 40}
    finally:
        mod.qwen4_projection = base
    return g, counter


def generate(m, arm, n=64):
    g, counter = arm
    prepare(m)
    counter.zero_()
    outputs = torch.empty(n, m, 2, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    for pos in range(L + n - 1):
        step(m, pos)
        g.replay()
        if pos >= L - 1:
            outputs[pos - L + 1].copy_(r.out_tokens_gpu[:m].view(m, 2))
            if pos == L - 1:
                torch.cuda.synchronize()
                first = time.perf_counter()
    torch.cuda.synchronize()
    end = time.perf_counter()
    assert counter.item() == 40 * (L + n - 1)
    assert (outputs[:, :, 0] >= 0).all() and (outputs[:, :, 0] < r.config.vocab_size).all()
    return dict(
        output_tps=n * m / (end - start),
        ttft_ms=(first - start) * 1000,
        tpot_ms=1000 * (end - first) / (n - 1),
        elapsed_us=(end - start) * 1e6,
        dispatches=int(counter.item()),
        tokens=outputs.cpu().tolist(),
    )


def compare(m):
    arms = [capture(m, b) for b in (False, True)]
    for arm in arms:
        generate(m, arm, 3)
    records = []
    for j in range(5):
        rec = {}
        for k in [0, 1] if j % 2 == 0 else [1, 0]:
            rec[["baseline", "candidate"][k]] = generate(m, arms[k])
        a, b = rec["baseline"], rec["candidate"]
        rec["greedy_equal"] = all(
            u[0] == v[0]
            for aa, bb in zip(a["tokens"], b["tokens"], strict=True)
            for u, v in zip(aa, bb, strict=True)
        )
        rec["top2_equal"] = a["tokens"] == b["tokens"]
        records.append(rec)
        print(m, j, a["output_tps"], b["output_tps"], rec["greedy_equal"], rec["top2_equal"])
        Path(f"/out/pairs{m}.json").write_text(json.dumps(records))


selected = {(row["m"], *row["weight"]) for row in obs["rows"] if row["m"] in (2, 8, 12)}
if r.decode_graphs:
    for size in sorted({s[0] for s in selected}):
        compare(size)


def controls():
    m = 10
    if m not in r.decode_graphs:
        return
    a = generate(m, capture(m, False))
    b = generate(m, capture(m, True))
    assert a["tokens"] == b["tokens"]
    print("fallback top2 matched")
    control = dict(m=m, top2_equal=True, dispatches=[a["dispatches"], b["dispatches"]])
    observed = Counter()

    def log_skinny(x, w, *, out):
        observed[(len(x), *w.shape)] += 1
        return sl(x, w, out=out)

    for size in (95, 96, 97):
        prepare(1)
        r.token_ids_gpu[:size].copy_(tokens[0].repeat(32)[:size])
        r.positions_gpu[:size].copy_(torch.arange(size, device="cuda", dtype=torch.int32))
        r.rope_positions_gpu[:size].copy_(r.positions_gpu[:size])
        r.req_slot_ids_gpu[:size].zero_()
        r.seq_lens_gpu[0] = size
        r.query_start_loc_gpu[0] = 0
        r.query_start_loc_gpu[1] = size
        r.query_start_loc_i64_gpu[:2].copy_(r.query_start_loc_gpu[:2])
        r.sample_rows_gpu[0] = size - 1
        if r.restore_slot_ids_gpu is not None:
            r.restore_slot_ids_gpu[0] = -1
        if r.save_slot_ids_gpu is not None:
            r.save_slot_ids_gpu[:size].fill_(-1)
        mod.skinny_linear = log_skinny
        try:
            r._run_prefill_varlen_forward(
                total_tokens=size, num_seqs=1, num_sample_rows=1, max_q_len=size, max_kv_len=size
            )
        finally:
            mod.skinny_linear = sl
        torch.cuda.synchronize()
    control["prefill"] = [dict(m=k[0], weight=k[1:], count=v) for k, v in observed.items()]
    print(control)
    Path("/out/control.json").write_text(json.dumps(control))


controls()


def check_eager(m):
    routes = Counter()

    def trial_projection(x, w, *, out):
        key = (len(x), *w.shape)
        routes[key] += 1
        fn = sl if key in selected else base
        return fn(x, w, out=out)

    def run(fn, n):
        prepare(m)
        torch.cuda.synchronize()
        start = time.perf_counter()
        values = []
        mod.qwen4_projection = fn
        try:
            for pos in range(L + n - 1):
                step(m, pos)
                r._run_decode_bucket_forward(m)
                if pos >= L - 1:
                    values.append(r.out_tokens_gpu[:m].tolist())
        finally:
            mod.qwen4_projection = base
        return dict(tokens=values, elapsed_s=time.perf_counter() - start)

    arms = [run(fn, 4) for fn in (base, trial_projection)]
    assert routes == {(m, 2048, 4096): 40 * (L + 3)}
    print("eager", m, [t["elapsed_s"] for t in arms], arms[0]["tokens"] == arms[1]["tokens"])
    Path(f"/out/eager{m}.json").write_text(
        json.dumps(dict(m=m, candidate_calls=sum(routes.values()), arms=arms))
    )


if not r.decode_graphs:
    for size in (8, 2, 12, 10):
        check_eager(size)

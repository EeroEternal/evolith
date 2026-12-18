# Checking FA4 attention samples

Use `evolith xengine-build-kernel-audit` with `--output-dtype fp16` and
`--measurements-json measurements.json`. Add a nonempty `fa4_row_checks`
array to the measurements object. Each entry represents one unmasked query
row at one head and batch, with exactly these fields.

| Field | Decoded values |
| --- | --- |
| `query` | 128 finite FP16 numbers |
| `keys` | N rows of 128 finite FP16 numbers, in key order |
| `values` | N matching FP16 rows, each magnitude at most 32768 |
| `scale_log2` | Positive finite FP32 multiplier from PTX parameter 9, including log₂(e) |
| `candidate_output` | All 128 observed FP16 output elements |
| `candidate_lse` | Observed finite FP32 natural log of the sum of the base-2 weights |

Export decoded numbers at full precision, for example with a tensor's
`.tolist()`. The checker rejects values that would need rounding to fit
the declared format. N runs from 1 through the smaller of 2²⁰ and
`--max-reduction-depth` (default 8192).

The audit derives the row budget κ from Q and K, including the minimum
normal charge for nonzero subnormal operands. It rejects κ above 1024.
It recomputes both error bounds from Lachesis `Proofs/FA4/Theorem.lean`
(revision `e1566d2`) using a 100-digit decimal reference. A successful
audit carries the samples into the gate JSON for independent replay.
Treat these files as containing raw model data.

This optional check covers only supplied rows. Collect complete keys and
values from the same run as the outputs. The checker cannot detect omitted
samples or establish launch safety. Split-KV merges have their own contract.

## BF16 causal attention and grouped-query attention

For the causal contract use `--output-dtype bf16` and supply the same fields
above with BF16 Q, K, V and output. Each row also requires a zero-based
`query_index` and the total `query_length`. Include **all** keys and values
in order, including the masked tail. Query and key magnitudes must be at
most 65536. The audit checks the entire input and binds the geometry and
masked tail into the digest.

The mask aligns the bottom right corners. Row i retains the first
`max(0, N + i + 1 - query_length)` keys. For an empty row the output must
be all zeros and the JSON LSE must be the string `"-inf"`. Other rows need
a finite FP32 LSE. The BF16 bound uses the number of blocks visited by the
whole 256-query tile, the minimum score magnitude charge and the column
maximum floor from Lachesis `Proofs/FA4Clc/Theorem.lean` and
`Proofs/FA4Clc/Output/Statement.lean` at revision `e1566d2`.

To test grouped-query dispatch use a live execution spec, for example

```json
{
  "entrypoint": "xengine_worker.attention:forward",
  "keys": 129,
  "mode": "bf16_causal",
  "query_heads": 4,
  "kv_heads": 2
}
```

Set each head count between 1 and 128. The query count in heads must be
divisible by the KV head count. Both default to 1. The default mode
`fp16` uses unmasked attention. The coordinator checks four query positions
per head and selects KV head `floor(h * kv_heads / query_heads)` for query
head h. For the example, query heads 0 and 1 share KV head 0, and heads
2 and 3 share KV head 1. The gate contract locks these settings. Static
rows alone cannot establish which KV head the candidate actually read.

The [SM120 measurements](benchmarks/fa4-causal-gqa-2026-12-18.json) cover
BF16 causal GQA with 2, 4 and 129 keys and FP16 unmasked GQA with 129 keys.
GPU negative controls disabled masking or reversed the KV head order.
The head mapping is tested numerically. The Lean proof covers the edited
causal BF16 PTX under its stated premises.

## RTX 6000D validation

Run the following in an offline container with one idle GPU and the repository
mounted read-only at `/workspace`. The SGLang v0.5.23 image uses its own
Python environment.

```sh
/opt/sglang/bin/python /workspace/scripts/check_fa4_gpu.py --seed 731
```

The [SM120 measurements](benchmarks/fa4-sm120-2026-12-18.json) use
`flash_attn.cute.flash_attn_func` with unmasked FP16 inputs, 131 query rows,
one head, width 128 and softmax scale 0.125. Each case checks finiteness of
all outputs, compares input bytes before and after execution, then validates
rows 0, 63, 128 and 130 against the decimal reference. The two negative
controls replace one observed LSE with 99 and one final output element with
2 after GPU execution. Peak utilization is the largest observed absolute
error divided by its bound across sampled output elements and LSE values.
A value above 1 fails.

The SM120 implementation differs from the edited SM103a PTX in Lachesis.
The measurements cover numerical agreement on generated inputs only.
They establish neither hardware safety nor model-level performance.

## Requiring a fixed sample set

Capture the reference inputs once from a trusted run. For example, in the
same container, write a fresh measurements file on a private writable mount.

```sh
/opt/sglang/bin/python /workspace/scripts/check_fa4_gpu.py \
    --seed 731 --capture-keys 129 --measurements-out /results/fa4.json
```

Capture mode runs only the requested uniform case. The random stream
therefore differs from the full sweep. Set the trusted
`XEngineRSITask.fa4_inputs_sha256` to the printed case's `inputs_sha256`.
The [two-device capture report](benchmarks/fa4-sm120-pinned-2026-12-18.json)
records the same digest on both devices.

In a trusted GPU probe call `capture_fa4_rows(candidate, q, k, v, scale, indices)`
from `evolith.xengine.fa4_probe` outside the timed region. Pass the actual candidate callable
with the FlashAttention forward signature, the same single-head inputs,
the ordinary FP32 softmax scale and the ordered query indices. The helper
synchronizes the device, checks input preservation and returns rows including
the observed outputs. Include these as `fa4_row_checks` in hot probe and
parity reports alongside the FP16 reduction layout audit. The example CLI
executes the installed FlashAttention implementation. A custom candidate
requires a probe that calls that candidate.

The task pin binds row order, multiplicity, key count, scale and all decoded
Q/K/V words. It cannot be dropped or changed within a locked gate contract.
Use `xengine-debug-parity --fa4-inputs-sha256 DIGEST` for offline diagnosis.
Leaving the task field unset preserves optional checks. A digest supplied
by a candidate cannot activate or replace a trusted pin. The digest does
not attest execution or prevent replay of a prior output for the same
inputs. Keep probe execution and artifact collection under trusted control.

## Fresh execution before XEngine acceptance

Enable `Evolith-TL-08` by passing `--fa4-execution fa4.json` to
`xengine-evolve`, `xengine-submit` or `xengine-resume`. Use the same trusted
configuration when resuming. For example, if the frozen worker contains
`worker/xengine_worker/attention.py` defining `forward`, use

```json
{"entrypoint":"xengine_worker.attention:forward","keys":129}
```

Replace the example with the actual candidate function and a key count
within the task's reduction limit. A function defined in the candidate's
pinned wheel can use a path such as `evokernels.sm120.attention:forward`.
The function must accept `(q, k, v, softmax_scale=..., causal=...,
return_lse=True)` and return CUDA output matching Q and FP32 natural-log LSE.
The probe uses the first configured CUDA device and the task image. Its
`python3` needs PyTorch and the dependencies of the selected function.
Use an immutable image digest when image identity matters.

The final admission check runs after the primary benchmark and parity
checks pass. It runs again on resume even when benchmark artifacts are
cached. The coordinator chooses a new 256-bit seed, reconstructs the
configured inputs independently, and checks every output element and
LSE for four queries per head of width 128 at softmax scale 0.125. The offline
driver checks the frozen archive SHA-256 before import, checks the
EvoKernels wheel pin when present, and verifies the selected module path.
Each decision writes a separate `fa4-execution-<seed>.json` beside the
parity report. These files are for audit and are never used to admit
another candidate. Fixed-input replay checks remain independently configurable.

The [GPU validation summary](benchmarks/fa4-xengine-2026-12-18.json)
uses small test wrappers calling FlashAttention 4. Both worker and wheel
paths ran on an RTX 6000D. Reusing an old response, relabeling its outputs
with the new seed, and returning zeros all failed. The controller trusts
the host, image and Python process. A candidate could delegate to another
correct implementation. This check does not establish hardware attestation
or demonstrate that a model benchmark dispatched the tested function.

## Batch invariance and offline model dispatch

Set `batch_invariance` to true in the execution file for Evolith-TL-09.
The driver repeats the single request, then pairs it with a reversed,
negated companion in both orders. The controller compares SHA-256 digests
of every target output and LSE against the numerically checked single run.
Serialization uses little-endian FP32, which represents finite FP16 and
BF16 exactly and preserves signed zero. This samples one shape and seed.
BF16 causal and GQA coverage here is empirical.

For Evolith-TL-10, supply `--model-dir` on the GPU host and add
`model_check` to the same execution file. This example uses Qwen/Qwen3-0.6B
revision `c1899de289a04d12100db370d81485cdf75e47ca`. Replace the entrypoint
with the function in your frozen worker.

```json
{
  "entrypoint": "xengine_worker.attention:forward",
  "keys": 129,
  "mode": "bf16_causal",
  "query_heads": 16,
  "kv_heads": 8,
  "batch_invariance": true,
  "model_check": {
    "weights_sha256": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "config_sha256": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "layers": 28,
    "prompt_ids": [785, 6722, 315, 9625, 374],
    "steps": 4
  }
}
```

The offline container mounts only the checkpoint files `config.json` and
`model.safetensors` from that directory, both read-only. Its image needs
Transformers with Qwen3 eager attention, safetensors and CUDA profiling.
The driver compares an eager run with a second run that calls the frozen
entrypoint at each layer. One unpadded prefill and three cached decode
steps must produce identical greedy token IDs and stay within the task's
maximum absolute cross-mode logit drift. Every layer must have the expected
query and KV lengths and a CUDA event containing `FlashAttentionForward`
inside its synchronized call. Missing profiler coverage fails the check.

This verifies the separate offline generation run. It cannot establish
which kernel a serving benchmark used, prove that a kernel's result was
consumed by an arbitrary wrapper, or measure throughput. The model, driver
and candidate share a trusted Python process.

See the [GPU results](benchmarks/lachesis-7-9-2026-12-18.json) and
[FP32 optimizer checks](adam-checks.md).

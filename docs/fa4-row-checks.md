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
samples or establish launch safety. Causal masks, BF16 kernels and
split-KV merges have different contracts.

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
from the script outside the timed region. Pass the actual candidate callable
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

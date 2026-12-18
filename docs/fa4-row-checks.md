# Checking FA4 attention samples

Use `evolith zstep-build-kernel-audit` with `--output-dtype fp16` and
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

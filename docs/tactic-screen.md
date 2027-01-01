# Screening paired GEMM tactics

Run `evolith xengine-screen-tactics --measurements trials.json --output screen.json`.
Use a fresh output file. This command only proposes candidates for further testing.

Supply a single JSON object with `experiment_sha256`, `hardware`, `source_rev`,
`toolchain`, and a `shapes` array. Hash a manifest binding the hardware,
software, operator, precision, inputs and measurement method. Keep different
experiments separate.

Each shape contains one exact operator identity (`mnk`, `input_dtype`,
`weight_dtype`, `output_dtype`, `accum_dtype`, `quant_format`, `epilogue`,
`layout`, `graph_mode`, `alignment_bytes`, plus optional `row_stride` /
`out_stride`), a `reference` trial and a nonempty `candidates` array. Two shapes
with the same `mnk` but different dtypes, epilogues, strides, or graph modes are
screened independently and never reuse proposals across identities; duplicate
full identities are rejected. Each trial records a unique `tactic` name, a
nonnegative `mismatches` count, a boolean `inputs_unchanged` and `durations_us`
in matched round order. Measure at least seven rounds after warmup. Use the same
inputs, rotate execution order and preserve failed observations. The caller must
verify the reference, input preservation and pairing. A digest alone cannot
prove these.

The screen requires clean outputs and preserved inputs, strictly lower latency in
at least six sevenths of the rounds and at least 3% lower median latency. The
lowest qualifying median wins, with lexical tactic order breaking ties. A null
proposal leaves the reference in place. Never interpolate unmeasured shapes.
Validate the proposal on real workloads against the approved incumbent before
any promotion. These exploratory thresholds confer no admission authority.

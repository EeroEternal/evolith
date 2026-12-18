# Screening paired GEMM tactics

Run `evolith xengine-screen-tactics --measurements trials.json --output screen.json`.
Use a fresh output file. This command only proposes candidates for further testing.

Supply a single JSON object with an `experiment_sha256` digest and a `shapes` array.
Hash a manifest binding the hardware, software, operator, precision, inputs and
measurement method. Keep different experiments separate.

Each shape contains one exact `mnk` triple, a `reference` trial and a nonempty
`candidates` array. Each trial records a unique `tactic` name, a nonnegative
`mismatches` count, a boolean `inputs_unchanged` and `durations_us` in matched
round order. Measure at least seven rounds after warmup. Use the same inputs,
rotate execution order and preserve failed observations. The caller must verify
the reference, input preservation and pairing. A digest alone cannot prove these.

The screen requires clean outputs and preserved inputs, strictly lower latency in
at least six sevenths of the rounds and at least 3% lower median latency. The
lowest qualifying median wins, with lexical tactic order breaking ties. A null
proposal leaves the reference in place. Never interpolate unmeasured shapes.
Validate the proposal on real workloads against the approved incumbent before
any promotion. These exploratory thresholds confer no admission authority.

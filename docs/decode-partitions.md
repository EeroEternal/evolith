# Screen decode row partitions

Use `evolith xengine-decode-partitions --measurements samples.json --output plan.json` to
propose ways to split a row-independent operator. The command writes a new file
and refuses to replace a previous report.

Collect one input file per operator, hardware, engine build, routing configuration
and reference. Record a SHA-256 digest of the experiment manifest in
`experiment_sha256`. Put actual decode row counts in `observed_rows`. Supply one
entry per measured width in `samples` with the following fields.

| Field | Measurement |
|---|---|
| rows | Number of rows in this invocation |
| reference_mismatches | Count of differing elements against the same inputs evaluated with the reference path |
| repeat_mismatches | Count of differing elements when rerunning the same path |
| durations_us | At least three positive measurements in microseconds |

Record failed widths too. The planner excludes any width with a mismatch and
finds an exact cover of each requested size by minimizing summed median latency.
It never fills a missing measurement with an interpolated cost. A size with no
exact cover is reported explicitly.

Treat these costs as predictions. Test the actual slices, including nonzero row
offsets, before evaluating the whole engine. A slice can change alignment,
kernel selection or routing behavior. Verify across concurrent and serial
requests and compare against the approved incumbent before promotion.

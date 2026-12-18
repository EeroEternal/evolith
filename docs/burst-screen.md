# Screen idle prefill windows

Run `evolith xengine-screen-bursts --observations trace.json --output screen.json`
on an isolated single-replica run with mixed steps disabled. Supply the SHA-256
of the original evidence as `experiment_sha256`, the scheduler's hard wait
limit as `max_wait_us`, and an explicit `single_request_budget_us` for added
waiting. Both budgets use integer microseconds.

Each entry in `batches` describes one observed burst into an idle server.
Provide a unique `batch_id`, nondecreasing integer `arrivals_ns` relative to
the first arrival, and the measured `prefill_steps` delta for that burst.
Use unchunked prompts that jointly fit the queue, sequence and token limits.
Exclude unrelated traffic and verify counter continuity before constructing
the trace. HTTP arrival times approximate scheduler submission times.

Zero is the control. Each additional trial is the smallest whole microsecond
strictly exceeding an observed maximum adjacent gap in an eligible burst.
The count includes split bursts whose last arrival precedes the overall
deadline and whose gaps fit the trial. Singleton wait is the configured
timer cost for an isolated arrival before runtime overhead. Timing alone
cannot establish a feasible batch on the device or a speedup. Check output
equivalence, latency and throughput in independent runs before promotion.

## Shortening just the first wait

Set the optional positive integer `followup_gap_us` to keep the later
inter-arrival window fixed. In this mode `gap_scope` is `first_request_only`.
Each trial varies only the first wait. Zero skips the initial wait, though
requests already queued together can still trigger the follow-up window.
The scheduler caps the first wait at the follow-up window. A batch whose
largest adjacent interval reaches that cap gets `followup_cap`, even when
the first interval alone is too long. The overall deadline always applies.
Use traces from the zero-wait control to screen opportunities. Re-measure
against the fixed-window incumbent to detect lost grouping.

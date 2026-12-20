# SM120 Qwen4 workspace trial and repeatability control

**Keep the baseline.** The workspace change measured −0.22% in pooled output throughput. In a later control with identical code on both sides, the same comparison measured −0.81%. Four pairs per experiment cannot establish a stable improvement or slowdown at this scale.

| Experiment | A output tok/s | B output tok/s | Paired change |
| --- | ---: | ---: | ---: |
| Gen26, baseline and workspace candidate | 273.24 | 272.64 | −0.22% |
| Gen27, baseline and baseline | 273.20 | 270.99 | −0.81% |

Gen26 reused existing scratch buffers when the requested shape matched, and sliced the first dimension when the remaining dimensions matched. Both arms used the experimental reserved-slot protections. Gen27 repeated the baseline under both labels. These are historical measurements with local experimental changes on XEngine c8986c3. They do not validate a new release or authorize a deployment.

## Reproduce the summary

Run `python scripts/report_sm120_pairs.py` from the repository root. The standard-library script reads [240 timing windows](windows.csv) and [two independent stage summaries](phases.json). It checks pairing, workload identity and timing values. Passing a separate CSV path analyzes that export alone.

Each arm reports completion tokens divided by summed wall seconds within a process, then a geometric mean across the four processes. Each process generated 3,456 output tokens. Within each input length, the script compares equal seeds, takes the geometric mean of the three ratios in each process pair, then gives each pair equal weight. TTFT and TPOT refer to the per-window median time to first token and median time per output token. Positive latency changes indicate slower responses.

| Input tokens | Concurrency | Prompts | Gen26 output rate | Gen26 TTFT | Gen26 TPOT | Gen27 output rate | Gen27 TTFT | Gen27 TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 4 | 8 | +0.55% | −1.76% | +0.61% | −0.05% | −2.64% | +1.45% |
| 129 | 4 | 8 | −0.38% | −2.60% | +0.66% | −2.35% | +9.95% | +1.33% |
| 513 | 3 | 9 | −0.64% | −0.49% | +0.64% | −0.54% | +0.46% | +0.78% |
| 1025 | 4 | 8 | −0.49% | +0.07% | +0.65% | −0.69% | +0.71% | +1.00% |
| 1519 | 1 | 3 | +0.23% | +0.17% | +0.32% | −0.23% | +0.09% | +0.31% |

## Measurement conditions

Two RTX 5090 cards on a shared host each ran four separate single-GPU processes. Card 0 ran AB then BA. Card 1 ran BA then AB. The second card started 45 seconds later. The CSV identifies cards by local ordinal and uses zero-based pair, order within pair and repeat numbers. Each process ran 16 warmup prompts and three rounds of fixed-seed synthetic requests against Qwen4-35B-A3B, with online NVFP4 experts, TP1, MTP depth 3, host PLE offload, 8 slots and 32 output tokens per request. XEngine ran in an offline vLLM 0.35.0 image. No vLLM engine comparison was performed.

Every measured process matched the reference schedule of 609 steps. Telemetry covered at least seven GPU and six host samples per second in each window. The two slowest 129-token TTFT windows in each experiment also had the two lowest initial worker-core frequency samples in that tier. The CSV gives the first observed frequency in MHz and its offset from the estimated window start in milliseconds. A sample can occur after the first token. These readings cannot establish causality. All windows remain in the results. The two campaigns ran at different times, so subtracting the control from Gen26 would be inappropriate.

## Separate phase observations

After Gen27 timing finished, each card ran one instrumented pass. Each pass matched 609 historical step digests, including draft results. Verification graph replay accounted for 39.48% of recorded CUDA event time, prefill 32.16%, MTP drafting 26.54%, decision and rollback 1.37%, and ordinary decode 0.46%. For 1025-token inputs prefill ranked first. The verification bucket with capacity four ran 306 times per card, including 147 calls with three active sequences.

CUDA events can include host launch gaps. Recorded phases cover only part of the engine. Host and stream times overlap. The data cannot assign a cost to padding alone. Further investigation should measure kernels inside the verification graph across observed active sequence counts.

The export omits raw traces, model tensors, prompts, generated content and machine identifiers. It supports recomputation of summary metrics. The underlying offline runs and output digest checks require the original experiment environment.

# SM120 Qwen4 Gen30 Verify Bucket-3 and Shared `CertifiedArgmaxHead`

**Promote candidate.** Adding `bucket=3` (12 tokens) to `verify_buckets` (eliminating 147 padded 3→4 sequence calls per pass) and sharing `Qwen4StepRunner._certified_head` with `Qwen4MtpDrafter` across greedy `verify` and `decode` (zero extra weight VRAM, with `is_sampling=True` falling back to full `logits_local_buf`) increased pooled output throughput by **+2.59%** over the Gen29 incumbent (301.55 → 309.34 output tok/s across 4 interleaved pairs on 2× RTX 5090; cumulative **+11.8%** over Gen27's 276.77 tok/s). All four pairs and all five input-length tiers improved.

| Pair | Arm A (Gen29) | Arm B (Gen30) | Paired change |
| --- | ---: | ---: | ---: |
| Card 0 pair 0 (AB) | 298.45 | 306.71 | +2.77% |
| Card 0 pair 1 (BA) | 298.60 | 307.47 | +2.97% |
| Card 1 pair 0 (BA) | 303.16 | 310.43 | +2.40% |
| Card 1 pair 1 (AB) | 306.06 | 312.81 | +2.20% |
| **Pooled geometric mean** | **301.55** | **309.34** | **+2.59%** |

## Per-tier results (4-pair geometric mean)

Positive latency percentages indicate slower responses; negative percentages indicate faster responses.

| Input tokens | Concurrency | Prompts | Output rate | Median TTFT | Median TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 4 | 8 | +5.85% | −4.67% | −7.35% |
| 129 | 4 | 8 | +2.70% | −0.29% | −3.70% |
| 513 | 3 | 9 | +2.63% | +0.58% | −4.14% |
| 1025 | 4 | 8 | +0.95% | −0.46% | −0.80% |
| 1519 | 1 | 3 | +1.81% | −0.23% | −3.09% |

## Phase attribution and rejected Gen30-a trial

An earlier Gen30-a trial routed `skinny_linear` to cuBLAS `torch.matmul` based on a 1.43×–3.21× L2-hot microbenchmark win, but regressed whole-engine cold-HBM throughput (−1.46%) and was rejected without promotion.

Gen30 (`verify bucket=3` + shared `CertifiedArgmaxHead`) cut `verify` stream time by **−4.75%** (−224.52 ms) and `decode` by **−4.36%** on Card 0 (`TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=64` across all 8 timed runs and the observe pass):

| Phase | Gen29 stream ms | Gen30 stream ms | Saved ms | Change |
| --- | ---: | ---: | ---: | ---: |
| `verify` | 4722.67 | 4498.14 | +224.52 | −4.75% |
| `prefill` | 3941.65 | 3939.34 | +2.31 | −0.06% |
| `draft` | 2190.24 | 2214.85 | −24.61 | +1.12% |
| `decision_rollback` | 168.31 | 175.03 | −6.72 | +3.99% |
| `decode` | 53.58 | 51.24 | +2.33 | −4.36% |
| **Total recorded** | **11076.45** | **10878.61** | **+197.84** | **−1.79%** |

## Measurement conditions

Same protocol as [Gen29](../qwen4-sm120-gen29/README.md): two RTX 5090 cards on a shared host, Card 0 running `AB BA` and Card 1 running `BA AB` staggered by 45 seconds, 16 warmup prompts, 3 repeats × 5 input lengths, Qwen4-35B-A3B with online NVFP4 experts, TP1, MTP depth 3, host PLE offload, 8 slots, and 32 output tokens per request in the offline vLLM 0.35.0 container. The export omits raw traces, model tensors, prompts, generated text, and machine identifiers.

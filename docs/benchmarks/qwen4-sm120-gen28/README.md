# SM120 Qwen4 Gen28 Split-V `local_top2_bf16` trial

**Promote candidate.** Replacing the single-CTA scalar `local_top2_bf16_kernel` with a two-stage Split-V 128-bit (`uint4`) vectorized + warp-shuffle reduction increased pooled output throughput by **+4.61%** (276.77 → 289.54 output tok/s across 4 interleaved pairs on 2× RTX 5090), well above the Gen27 A/A control noise band (−0.81%, median |Δ| 0.57%). All four pairs and all five input-length tiers improved, while preserving bit-exact `(val DESC, idx ASC)` outputs across all 609 measured steps.

| Pair | Arm A (baseline) | Arm B (Gen28) | Paired change |
| --- | ---: | ---: | ---: |
| Card 0 pair 0 (AB) | 271.03 | 284.85 | +5.10% |
| Card 0 pair 1 (BA) | 270.06 | 285.25 | +5.63% |
| Card 1 pair 0 (BA) | 282.72 | 297.75 | +5.32% |
| Card 1 pair 1 (AB) | 283.55 | 290.49 | +2.45% |
| **Pooled geometric mean** | **276.77** | **289.54** | **+4.61%** |

## Per-tier results (4-pair geometric mean)

Positive latency percentages indicate slower responses; negative percentages indicate faster responses.

| Input tokens | Concurrency | Prompts | Output rate | Median TTFT | Median TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 4 | 8 | +4.59% | −2.07% | −4.24% |
| 129 | 4 | 8 | +4.40% | −0.48% | −5.76% |
| 513 | 3 | 9 | +5.13% | −1.41% | −6.28% |
| 1025 | 4 | 8 | +4.27% | −3.98% | −4.29% |
| 1519 | 1 | 3 | +4.90% | −0.87% | −6.85% |

## Phase attribution and exactness (Card 0, 609 measured steps)

An independent instrumented pass on Card 0 matched **669/669** total steps (**609/609** measured steps, including all MTP draft tokens) against the Gen27 reference digests with **0 mismatches**. All 8 timed processes reported `TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=64`.

| Phase | Calls | Gen27 stream ms | Gen28 stream ms | Saved ms | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| `verify` | 532 | 4892.37 | 4717.98 | +174.39 | −3.56% |
| `prefill` | 68 | 3972.52 | 3969.87 | +2.65 | −0.07% |
| `draft` | 600 | 3270.33 | 2793.97 | +476.36 | −14.57% |
| `decision_rollback` | 600 | 163.48 | 173.61 | −10.13 | +6.20% |
| `decode` | 9 | 55.60 | 54.20 | +1.41 | −2.53% |
| **Total recorded** | — | **12354.30** | **11709.62** | **+644.68** | **−5.22%** |

Note: In two of the four candidate timed runs (`order=0` on `513` repeat 1), concurrent prompt arrival timing shifted one prefill across a scheduler tick (47 vs 46 steps, 610 vs 609 total steps) with identical 3,456 output tokens; the independent 609-step digest pass confirmed 0 token or draft divergence.

## Measurement conditions

Same protocol as [Gen26–27](../qwen4-sm120-gen26-27/README.md): two RTX 5090 cards on a shared host, Card 0 running `AB BA` and Card 1 running `BA AB` staggered by 45 seconds, 16 warmup prompts, 3 repeats × 5 input lengths, Qwen4-35B-A3B with online NVFP4 experts, TP1, MTP depth 3, host PLE offload, 8 slots, and 32 output tokens per request in the offline vLLM 0.35.0 container. The export omits raw traces, model tensors, prompts, generated text, and machine identifiers.

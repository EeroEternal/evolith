# SM120 Qwen4 Gen29 Certified Exact-Argmax LM Head in MTP Drafting

**Promote candidate.** Wiring `evokernels.sm120.certified_lm_head.CertifiedArgmaxHead` (INT8 screen + Cauchy-Schwarz certificate + exact BF16 rescore) into single-GPU `Qwen4MtpDrafter` increased pooled output throughput by **+3.98%** over the Gen28 incumbent (288.28 → 299.74 output tok/s across 4 interleaved pairs on 2× RTX 5090; cumulative **+8.7%** over Gen27's 276.77 tok/s). All four pairs and all five input-length tiers improved.

| Pair | Arm A (Gen28) | Arm B (Gen29) | Paired change |
| --- | ---: | ---: | ---: |
| Card 0 pair 0 (AB) | 286.92 | 297.47 | +3.68% |
| Card 0 pair 1 (BA) | 285.08 | 299.91 | +5.20% |
| Card 1 pair 0 (BA) | 291.32 | 300.30 | +3.08% |
| Card 1 pair 1 (AB) | 289.84 | 301.30 | +3.95% |
| **Pooled geometric mean** | **288.28** | **299.74** | **+3.98%** |

## Per-tier results (4-pair geometric mean)

Positive latency percentages indicate slower responses; negative percentages indicate faster responses.

| Input tokens | Concurrency | Prompts | Output rate | Median TTFT | Median TPOT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 127 | 4 | 8 | +1.47% | −3.41% | +2.44% |
| 129 | 4 | 8 | +4.06% | +3.54% | −4.58% |
| 513 | 3 | 9 | +5.22% | −3.02% | −5.20% |
| 1025 | 4 | 8 | +3.42% | −2.38% | −2.71% |
| 1519 | 1 | 3 | +5.56% | −1.41% | −8.67% |

Note on `127` repeat 0 (`34 → 40` steps): An independent zero-extra-sync token+draft digest check confirmed steps 0–71 (all 60 warmup steps plus the first 12 steps of `extra127 r=0`) matched bit-for-bit; at step 72, faster Gen29 execution triggered a scheduler tick ~1.5 ms earlier while only 1 of 3 Wave-2 prompts had arrived (`1 + 2` split vs `3`), adding 6 scheduling steps with zero token divergence. `extra127` repeats 1 and 2 matched step counts identically (44 and 37 steps) and improved output rate by +4.5% to +4.8%.

## Phase attribution and exactness (Card 0)

An independent instrumented pass on Card 0 matched all 60 warmup steps and all 13 non-shifted benchmark windows bit-for-bit against Gen28 (`TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=64` across all 8 timed runs and the observe pass).

| Phase | Gen28 stream ms | Gen29 stream ms | Saved ms | Change |
| --- | ---: | ---: | ---: | ---: |
| `verify` | 4717.98 | 4722.67 | −4.69 | +0.10% |
| `prefill` | 3969.87 | 3941.65 | +28.22 | −0.71% |
| `draft` | 2793.97 | 2190.24 | +603.73 | −21.61% |
| `decision_rollback` | 173.61 | 168.31 | +5.30 | −3.05% |
| `decode` | 54.20 | 53.58 | +0.62 | −1.14% |
| **Total recorded** | **11709.62** | **11076.45** | **+633.18** | **−5.41%** |

## Measurement conditions

Same protocol as [Gen28](../qwen4-sm120-gen28/README.md): two RTX 5090 cards on a shared host, Card 0 running `AB BA` and Card 1 running `BA AB` staggered by 45 seconds, 16 warmup prompts, 3 repeats × 5 input lengths, Qwen4-35B-A3B with online NVFP4 experts, TP1, MTP depth 3, host PLE offload, 8 slots, and 32 output tokens per request in the offline vLLM 0.35.0 container. The export omits raw traces, model tensors, prompts, generated text, and machine identifiers.

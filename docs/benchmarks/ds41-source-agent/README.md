# DeepSeek V4.1 Flash 1214 on SM120, Waves 10–12

Keep the XEngine incumbent. No BFP variant improved its measured throughput or passed every correctness check across repeats. These observations confer no serving approval.

| Run IDs | Collective policy | Tasks passed | Output tok/s | Task P95 ms |
|---|---|---:|---:|---:|
| wave11/default | XEngine default BFP=1 | 348/350 | 40.39 | 1851.26 |
| wave11/stage1, repeat/r2, repeat/r3 | Global BFP=2 | 1048/1050 | 36.83 | 2069.73 |
| wave12/attn | Attention only BFP=2 | 344/350 | 38.45 | 1964.29 |
| wave12/moe, confirm/r2, confirm/r3 | MoE only BFP=2 | 1047/1050 | 38.53 | 1964.34 |
| v035 | vLLM 0.35.0 reference | 343/350 | 38.28 | 1717.84 |

Both three-run series passed 350/350 on their first attempt. Retain the later failures. Series P95 pools all task durations from the original logs. The selective policies changed only the named backbone collectives. The comparisons used TP8, DSpark K5, prefix caching, 2048-token chunks, eight slots and serial clients. The vLLM contract differs in its baseline manifest. The default and reference each ran once, so the observed 5.53% throughput difference warrants replication.

The earlier Wave 10 control, candidate and overlap runs recorded 34.69, 34.97 and 34.79 tok/s respectively. The candidate judge digest differs from the control. Exclude it from matched comparisons and keep the entire wave separate from the later campaign.

The next profiling target is the request after source return. Its mean first event took 749.16 ms on the incumbent versus 591.23 ms on vLLM. Separate prefill, scheduling and transport before assigning a cause.

## Measurement contract

These are GPU measurements of a **synthetic development workload** on eight RTX 6000D cards. They are diagnostic evidence only. Each run executes the same 350 task IDs across four rotating Python fixtures. Each task makes four serial HTTP requests through Nebula, forcing one source read followed by three definition-line questions. The final two questions reuse the conversation. Repeats share the same tasks.

[Observations](observations.json) retain per-run SHA-256 digests of the original JSONL bytes and of the ordered array of 14 contracts (sorted keys, compact JSON). The private logs are excluded. Each run passed the task-order, contract digest and 1,400 HTTP status checks. Every failed task gave line 86 for the definition of `env_int` on line 85. An HTTP success alone cannot establish correctness.

Output throughput divides reported output tokens by the sum of the 14 active group durations, excluding startup and inter-group pacing. Combine runs by summing tokens and durations before dividing. Task P95 uses nearest rank on the sum of the four request durations. Stage latencies are mean first streaming events, which may precede visible text. The follow-up statistic includes every follow-up regardless of cache telemetry.

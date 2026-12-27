# Qwen4 offline decode graph regression

Two TP=1 experiments on RTX 6000D reported CUDA error 700 on the first batch-2
replay after cycle 4. In the [synchronized reproduction](failure.json), the same
input passed on a fresh runner and all 42 intervening outputs matched. The
failing kernel and the underlying allocation lifetime remain unresolved.

The [diagnostic](../../../scripts/check_qwen4_graph_replay.py) fixes the trial
sequence to the synchronized reproduction. Its A/A control uses batch 12.
The original search used batch 1, so the allocation history can differ.
The diagnostic observes prefixes eagerly while trial
graphs are in use. Each group returns before the runner synchronizes, checks
the restored hooks, resets inputs and calls XEngine's native graph recapture.
A failed check ends the process. Never reuse a failed runner.

## Run offline

Use a fresh offline container with one idle RTX 6000D, private IPC, 32 GiB
shared memory and networking disabled. The validation used SGLang v0.5.23,
PyTorch 2.14.1+cu130, Triton 3.8.0 and driver 595.99.02. Use the worker commit
and EvoKernels wheel pinned in [context.json](../qwen4-issue216-validation/context.json).
The probe checks the runner, graph lifecycle module and both operator source
hashes at startup. Verify the wheel digest and container versions separately.

Mount Qwen4-35B-A3B BF16 including its compatible tokenizer at `/model`,
the XEngine worker package root at `/worker`, the extracted wheel at `/kernels`
and this checkout at `/repo`, all read-only. With Evolith dependencies installed,
run the following inside the container.

```sh
PYTHONPATH=/repo/src:/kernels:/worker EVOLITH_EVOKERNELS_REPO=/kernels \
  python -u /repo/scripts/check_qwen4_graph_replay.py
```

Expect two recaptures and 44 exact SHA-256 comparisons of 64-step int32 top-2
outputs. The initial and final batch-2 inputs match. Between them the probe
repeats six batch sizes seven times. Hashes are specific to this TP=1 fixture.

## Scope of evidence

The [long run](stability.json) used the earlier experimental search harness
with the same eager observation and recapture sequence. It ran for 3,562 seconds
including initialization and sampling intervals. All six recaptures completed.
Across 263 samples, each repeated input within a cycle gave the same digest.
One of 36 configurations passed screening and failed confirmation.
The fixed regression checks replay correctness only. It cannot establish a
speedup or authorize deployment.

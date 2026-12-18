# Sampled FP32 AdamW and L2 checks

Evolith-TL-11 implements the element formulas and propagated absolute
error radii in Lachesis `Proofs/AdamW/Output`. The audit checks all three
observed outputs against high-precision decimal references. It rejects
nonfinite values, values that cannot round-trip through FP32, uncertified
divisors or square roots, and intermediate magnitudes outside the bounds.
A peak of 1 means an observed error reached its allowed radius.

On a CUDA host with CuPy, expose one GPU and run

```sh
python scripts/check_adam_gpu.py --output samples.json
```

Pass `--measurements-json samples.json --output-dtype fp32` to
`xengine-build-kernel-audit` with the usual source and artifact arguments.
For a candidate audit, collect that candidate's actual measurements.
The script runs a standalone CUDA implementation of the prescribed FMA
order for 32 elements, three steps and two decay modes. Its samples are
for validation only. The optional payload has this form.

```json
{
  "adam_checks": [{
    "mode": "adamw", "p": 2, "m": 0, "v": 0, "g": 1,
    "beta1": 0, "beta2": 0, "correction1": 1, "correction2": 1,
    "epsilon": 1, "rate": 0.5, "decay": 0.5,
    "output": {"p": 1.25, "m": 1, "v": 1}
  }]
}
```

Use `adamw` for decoupled decay and `l2` to add decay to the gradient
before updating moments. Supply the FP32 bias-correction divisors actually
passed to the kernel. The checker does not infer them from the step.
XEngine checks supplied samples again on admission. Coverage depends on
the collector and does not extend to unseen elements, the full training
loop or the original Transformer Engine binary.

The [GPU results](benchmarks/lachesis-7-9-2026-12-18.json) include an
exploratory comparison with fused PyTorch AdamW and Adam. Estimating each
divisor as FP32(1 − β^step) gave 46 violations. Rounding the power to FP32
before subtracting gave one. These runs used inferred corrections and a
different implementation. They establish neither equivalence nor a defect
in PyTorch. The checker retains the same bounds for all samples.

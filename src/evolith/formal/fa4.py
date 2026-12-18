"""Sampled FA4 f16 row checks from Lachesis Proofs/FA4/Theorem.lean.

The scale is the decoded f32 PTX parameter (already includes log2(e)).
These numerical checks assume unmasked rows. They cannot establish launch
safety, sample provenance, or a Lean proof for a different kernel.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
import hashlib
import math
import struct


@dataclass(frozen=True)
class Fa4RowReport:
    violations: tuple[str, ...]
    max_bound_utilization: float
    inputs_sha256: str | None = None

    @property
    def passed(self) -> bool:
        return not self.violations


def _word(value: object, fmt: str, name: str) -> float:
    if type(value) in (int, float):
        try:
            decoded = struct.unpack(fmt, struct.pack(fmt, value))[0]
            if math.isfinite(decoded) and decoded == value:
                return decoded
        except (OverflowError, struct.error):
            pass
    dtype = "fp16" if fmt == "e" else "fp32"
    raise ValueError(f"{name} must contain finite, exactly representable {dtype} values")


def _row(raw: object, name: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != 128:
        raise ValueError(f"{name} must have 128 columns")
    return [_word(x, "e", name) for x in raw]


def _ticks(row: list[float]) -> list[int]:
    # All finite halves are integer multiples of 2^-24.
    return [int(x * 2**24) for x in row]


def _charge(x: int) -> int:
    return max(abs(x), 2**10) if x else 0


def _check_row(item: object, limit: int) -> tuple[Decimal, str, bytes]:
    fields = {"query", "keys", "values", "scale_log2", "candidate_output", "candidate_lse"}
    if not isinstance(item, dict) or set(item) != fields:
        raise ValueError(f"expected exactly {', '.join(sorted(fields))}")
    keys, values = item["keys"], item["values"]
    if not isinstance(keys, list) or not 1 <= len(keys) <= min(limit, 2**20):
        raise ValueError("key count outside trusted reduction depth or FA4 range")
    if not isinstance(values, list) or len(values) != len(keys):
        raise ValueError("values must have one row per key")
    q = _row(item["query"], "query")
    query = _ticks(q)
    charges = [_charge(x) for x in query]
    output = _row(item["candidate_output"], "candidate_output")
    lse = _word(item["candidate_lse"], "f", "candidate_lse")
    scale = _word(item["scale_log2"], "f", "scale_log2")
    if scale <= 0:
        raise ValueError("scale_log2 must be positive")

    # Encode the decoded words, including signed zero. Outputs vary by candidate.
    digest = hashlib.sha256(struct.pack("<If128e", len(keys), scale, *q))
    scores = []
    budget = 0
    for key in keys:
        key_row = _row(key, "key")
        digest.update(struct.pack("<128e", *key_row))
        k = _ticks(key_row)
        budget = max(budget, sum(a * _charge(b) for a, b in zip(charges, k)))
        scores.append(sum(a * b for a, b in zip(query, k)))
    unit = Fraction(scale) / 2**48
    if budget * unit > 1024:
        raise ValueError("row budget kappa exceeds 1024")

    # Exact integer dot products and budget above. Keep the transcendental
    # reference independent of the caller's Decimal precision and traps.
    with localcontext(Context(prec=100)):
        step = Decimal(unit.numerator) / unit.denominator
        kappa = budget * step
        blocks = (len(keys) + 127) // 128
        eps = Decimal(3) / 2048 + (blocks + kappa) / 2**17
        delta = Decimal(5 * blocks) / 2**20
        floor = Decimal(1) / 2**25
        ln2 = Decimal(2).ln()
        total = Decimal(0)
        sums = [Decimal(0)] * 128
        magnitudes = sums.copy()
        maxima = [0.0] * 128
        for score, row in zip(scores, values):
            weight = (score * step * ln2).exp()
            total += weight
            value_row = _row(row, "value")
            digest.update(struct.pack("<128e", *value_row))
            for col, v in enumerate(value_row):
                if abs(v) > 2**15:
                    raise ValueError("absolute value of V exceeds 32768")
                term = weight * Decimal.from_float(v)
                sums[col] += term
                magnitudes[col] += abs(term)
                maxima[col] = max(maxima[col], abs(v))

        reference = total.ln()
        bound = (
            Decimal(1) / 2**13 + Decimal(blocks) / 2**19 + kappa / 2**18 + abs(reference) / 2**22
        )
        worst = abs(Decimal.from_float(lse) - reference) / bound
        field = "candidate_lse"
        for col, actual in enumerate(output):
            error = abs(Decimal.from_float(actual) * total - sums[col])
            bound = (
                eps * magnitudes[col] + (delta * Decimal.from_float(maxima[col]) + floor) * total
            )
            ratio = error / bound
            if ratio > worst:
                worst, field = ratio, f"candidate_output[{col}]"
        return worst, field, digest.digest()


def verify_fa4_row_checks(
    checks: object, *, output_dtype: object, max_reduction_depth: int
) -> Fa4RowReport:
    """Check JSON rows against the f16 output and natural-log LSE bounds."""
    errors = []
    peak = 0.0
    inputs = hashlib.sha256(b"evolith.fa4.fp16.v1")
    if type(max_reduction_depth) is not int or max_reduction_depth < 1:
        errors.append("expected a positive integer reduction depth")
    elif output_dtype != "fp16" or not isinstance(checks, list) or not checks:
        errors.append("expected fp16 kernel output and a nonempty row list")
    else:
        for index, item in enumerate(checks):
            try:
                ratio, field, row_digest = _check_row(item, max_reduction_depth)
                inputs.update(row_digest)
                peak = max(peak, float(ratio))
                if ratio > 1:
                    errors.append(f"row {index} {field} exceeds its error bound ({ratio:.6g}x)")
            except ValueError as exc:
                errors.append(f"row {index} {exc}")
    return Fa4RowReport(
        tuple(
            f"[Evolith-TL-07] fa4_row_checks {error} | FA4 accuracy unverified "
            "| Fix: supply unmasked f16 rows, decoded f32 scale_log2 and natural-log f32 LSE."
            for error in errors
        ),
        peak,
        inputs.hexdigest() if not errors else None,
    )

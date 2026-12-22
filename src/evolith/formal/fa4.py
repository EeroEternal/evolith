"""Sampled FA4 row bounds from Lachesis Proofs/{FA4,FA4Clc}/Theorem.lean.

The scale is the decoded f32 PTX parameter (already includes log2(e)).
FP16 rows are unmasked. BF16 rows are right-aligned causal. They cannot establish launch
safety, sample provenance, or a Lean proof for a different kernel.
"""

import hashlib
import math
import struct
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction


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


def _row(raw: object, name: str, bf16: bool) -> list[float]:
    if not isinstance(raw, list) or len(raw) != 128:
        raise ValueError(f"{name} must have 128 columns")
    if not bf16:
        return [_word(x, "e", name) for x in raw]
    row = [_word(x, "f", name) for x in raw]
    if any(struct.pack("<f", x)[:2] != b"\0\0" for x in row):
        raise ValueError(f"{name} must contain exact bf16 words")
    if name in ("query", "key") and max(map(abs, row)) > 2**16:
        raise ValueError(f"{name} magnitude exceeds 65536")
    return row


def _causal_counts(length: object, index: object, keys: int) -> tuple[int, int]:
    if (
        type(length) is not int
        or type(index) is not int
        or not 0 <= index < length < 2**31
        or length + 128 > keys + 2**31
    ):
        raise ValueError("invalid causal query length or index")
    kept = max(0, keys + index + 1 - length)
    # The scheduler visits blocks for the whole 256-query tile, even when
    # only a short prefix contributes to this row.
    stop = keys - length + 256 * (index // 256 + 1)
    visits = max(1, min((keys + 127) // 128, (stop + 127) // 128))
    return kept, visits


def _check_row(item: object, limit: int, bf16: bool) -> tuple[Decimal, str, bytes]:
    fields = {"query", "keys", "values", "scale_log2", "candidate_output", "candidate_lse"}
    if bf16:
        fields.update(("query_index", "query_length"))
    if not isinstance(item, dict) or set(item) != fields:
        raise ValueError(f"expected exactly {', '.join(sorted(fields))}")
    keys, values = item["keys"], item["values"]
    if not isinstance(keys, list) or not 1 <= len(keys) <= min(limit, 2**20):
        raise ValueError("key count outside trusted reduction depth or FA4 range")
    if not isinstance(values, list) or len(values) != len(keys):
        raise ValueError("values must have one row per key")
    kept, blocks = len(keys), (len(keys) + 127) // 128
    if bf16:
        kept, blocks = _causal_counts(item["query_length"], item["query_index"], len(keys))
    q = _row(item["query"], "query", bf16)
    output = _row(item["candidate_output"], "candidate_output", bf16)
    scale = _word(item["scale_log2"], "f", "scale_log2")
    if scale <= 0:
        raise ValueError("scale_log2 must be positive")
    if kept:
        lse = _word(item["candidate_lse"], "f", "candidate_lse")
    elif item["candidate_lse"] != "-inf" or any(output):
        raise ValueError("empty causal row requires zero output and '-inf' LSE")

    fmt = "<128f" if bf16 else "<128e"
    digest = hashlib.sha256(struct.pack("<If", len(keys), scale))
    if bf16:
        digest.update(struct.pack("<II", item["query_length"], item["query_index"]))
    digest.update(struct.pack(fmt, *q))
    # Use exact multiples of the smallest subnormal, including for dot products.
    ticks = 2**133 if bf16 else 2**24
    normal = 128 if bf16 else 1024
    query = [int(x * ticks) for x in q]
    charges = [max(abs(x), normal) if x else 0 for x in query]
    scores = []
    budget = 2**140 if bf16 and kept else 0  # 2^-126 in squared bf16 ticks
    for j, key in enumerate(keys):
        key_row = _row(key, "key", bf16)
        digest.update(struct.pack(fmt, *key_row))
        if j >= kept:
            continue
        k = [int(x * ticks) for x in key_row]
        budget = max(budget, sum(a * max(abs(b), normal) for a, b in zip(charges, k, strict=True) if b))
        scores.append(sum(a * b for a, b in zip(query, k, strict=True)))
    unit = Fraction(scale) / (ticks * ticks)
    if budget * unit > 1024:
        raise ValueError("row budget kappa exceeds 1024")

    # Exact integer dot products and budget above. Keep the transcendental
    # reference independent of the caller's Decimal precision and traps.
    with localcontext(Context(prec=100)):
        step = Decimal(unit.numerator) / unit.denominator
        kappa = budget * step
        base = Decimal(9) / 1024 if bf16 else Decimal(3) / 2048
        eps = base + (blocks + kappa) / 2**17
        delta = Decimal(5 * blocks) / (2**23 if bf16 else 2**20)
        floor = Decimal(1) / (2**134 if bf16 else 2**25)
        ln2 = Decimal(2).ln()
        total = Decimal(0)
        sums = [Decimal(0)] * 128
        magnitudes = sums.copy()
        maxima = [2.0**-104 if bf16 else 0.0] * 128
        for j, row in enumerate(values):
            value_row = _row(row, "value", bf16)
            digest.update(struct.pack(fmt, *value_row))
            if max(map(abs, value_row)) > 2**15:
                raise ValueError("absolute value of V exceeds 32768")
            if j >= kept:
                continue
            weight = (scores[j] * step * ln2).exp()
            total += weight
            for col, v in enumerate(value_row):
                term = weight * Decimal.from_float(v)
                sums[col] += term
                magnitudes[col] += abs(term)
                maxima[col] = max(maxima[col], abs(v))

        if not kept:
            return Decimal(0), "empty", digest.digest()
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
    """Check JSON rows against the output and natural-log LSE bounds."""
    errors = []
    peak = 0.0
    bf16 = output_dtype == "bf16"
    inputs = hashlib.sha256(b"evolith.fa4.bf16.causal.v1" if bf16 else b"evolith.fa4.fp16.v1")
    if type(max_reduction_depth) is not int or max_reduction_depth < 1:
        errors.append("expected a positive integer reduction depth")
    elif output_dtype not in ("fp16", "bf16") or not isinstance(checks, list) or not checks:
        errors.append("expected fp16 or bf16 kernel output and a nonempty row list")
    else:
        for index, item in enumerate(checks):
            try:
                ratio, field, row_digest = _check_row(item, max_reduction_depth, bf16)
                inputs.update(row_digest)
                peak = max(peak, float(ratio))
                if ratio > 1:
                    errors.append(f"row {index} {field} exceeds its error bound ({ratio:.6g}x)")
            except ValueError as exc:
                errors.append(f"row {index} {exc}")
    return Fa4RowReport(
        tuple(
            f"[Evolith-TL-07] fa4_row_checks {error} | FA4 accuracy unverified "
            "| Fix: check unmasked FP16 or causal BF16 rows, decoded scale_log2 and natural-log LSE."
            for error in errors
        ),
        peak,
        inputs.hexdigest() if not errors else None,
    )

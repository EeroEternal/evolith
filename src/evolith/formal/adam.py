"""FusedAdam element checks following Lachesis Proofs/AdamW/Output/{Formula,Estimate}.

These are high precision numerical checks of decoded FP32 samples. They do
not establish PTX safety, coverage of a tensor or a machine-checked proof.
"""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
import math
import struct


@dataclass(frozen=True)
class AdamReport:
    violations: tuple[str, ...]
    max_bound_utilization: float

    @property
    def passed(self):
        return not self.violations


@dataclass(frozen=True)
class _Ball:
    value: Decimal
    radius: Decimal = Decimal(0)

    def flush(self):
        return _Ball(self.value, self.radius + Decimal(2) ** -126)

    def rounded(self, units=1, exponent=120):
        magnitude = abs(self.value) + self.radius
        if magnitude > 2**exponent:
            raise ValueError("operation exceeds the certified magnitude range")
        return _Ball(self.value, self.radius + units * magnitude / 2**24 + Decimal(2) ** -124)

    def add(self, other, *, subtract=False):
        a, b = self.flush(), other.flush()
        return _Ball(
            a.value - b.value if subtract else a.value + b.value, a.radius + b.radius
        ).rounded()

    def mul(self, other, addend=None):
        a, b = self.flush(), other.flush()
        value = a.value * b.value
        radius = a.radius * (abs(b.value) + b.radius) + abs(a.value) * b.radius
        if addend is not None:
            # The PTX FMA charges a single final rounding.
            c = addend.flush()
            value += c.value
            radius += c.radius
        return _Ball(value, radius).rounded()

    def div(self, other):
        a, b = self.flush(), other.flush()
        lower = b.value - b.radius
        if lower < Decimal(2) ** -126 or abs(b.value) + b.radius > 2**126:
            raise ValueError("divisor interval outside [2^-126,2^126]")
        value = a.value / b.value
        return _Ball(value, (a.radius + abs(value) * b.radius) / lower).rounded(6, 40)

    def sqrt(self, fixed_zero):
        a = self.flush()
        if a.value == 0 and fixed_zero:
            return _Ball(Decimal(0)).rounded(4, 39)
        if a.value - a.radius < Decimal(2) ** -126:
            raise ValueError("uncertified square-root domain")
        root = a.value.sqrt()
        return _Ball(root, a.radius / root).rounded(4, 39)


def _word(x):
    if type(x) in (int, float):
        try:
            word = struct.unpack("<f", struct.pack("<f", x))[0]
            if math.isfinite(word) and word == x:
                return _Ball(Decimal.from_float(word))
        except (OverflowError, struct.error):
            pass
    raise ValueError("expected finite exactly representable FP32 values")


def _element(item):
    fields = (
        "p",
        "m",
        "v",
        "g",
        "beta1",
        "beta2",
        "correction1",
        "correction2",
        "epsilon",
        "rate",
        "decay",
    )
    if (
        not isinstance(item, dict)
        or set(item) != set(fields) | {"mode", "output"}
        or item["mode"] not in ("adamw", "l2")
    ):
        raise ValueError("expected AdamW or L2 element with explicit settings")
    output = item["output"]
    if not isinstance(output, dict) or set(output) != {"p", "m", "v"}:
        raise ValueError("expected output p, m and v")
    p, m, v, g, b1, b2, c1, c2, eps, rate, decay = (_word(item[key]) for key in fields)
    one = _Ball(Decimal(1))
    adamw = item["mode"] == "adamw"
    # Only certify the exact-zero shortcut when both terms are independently zero.
    fixed_zero = v.value == 0 and g.value == 0 and (adamw or decay.value == 0 or p.value == 0)
    if not adamw:
        g = decay.mul(p, g)
    m = b1.mul(m, one.add(b1, subtract=True).mul(g))
    v = b2.mul(v, g.mul(one.add(b2, subtract=True).mul(g)))
    denom = eps.add(v.div(c2).sqrt(fixed_zero))
    direction = m.div(c1).div(denom)
    update = decay.mul(p, direction) if adamw else direction
    p = p.add(rate.mul(update), subtract=True)
    return {
        name: abs(_word(output[name]).value - ref.value) / ref.radius
        for name, ref in (("p", p), ("m", m), ("v", v))
    }


def verify_adam_checks(checks: object) -> AdamReport:
    """Validate every sampled element and return the worst error divided by its radius."""
    errors = []
    peak = 0.0
    if not isinstance(checks, list) or not checks:
        errors.append("expected nonempty adam_checks")
    else:
        with localcontext(Context(prec=160)):
            for index, item in enumerate(checks):
                try:
                    for name, ratio in _element(item).items():
                        peak = max(peak, float(ratio))
                        if ratio > 1:
                            errors.append(
                                f"element {index} {name} exceeds its radius ({ratio:.6g}x)"
                            )
                except ValueError as exc:
                    errors.append(f"element {index} {exc}")
    return AdamReport(
        tuple(
            f"[Evolith-TL-11] {error} | FusedAdam update unverified | Fix: check FP32 inputs, host corrections and all three outputs."
            for error in errors
        ),
        peak,
    )

"""Backend-neutral pow tables: exponent classes, binomial series and padding.

f(x) = x**p for a static exponent p. Its Taylor coefficients are binom(p, i) * c**(p - i)
and f^(d+1)(x) = [prod_{j=0}^{d} (p - j)] * x**(p - d - 1), so on a sign-consistent
domain f^(d) is monotone and Theorem 1 of Streeter & Dillon selects the endpoint
ratios. The sign of the product orders them; on negative arguments (real odd or
integer powers) the factor x**(p - d - 1) adds the sign of its parity.

`native` names the JAX primitive whose forward/JVP chain the fixed coefficients
follow: "sqrt", "rsqrt", "cbrt" (the real cube root), "reciprocal" (integer
power -1 / ordinary division), "pow" (lax.pow with the exponent as a
literal), or "ipow" (lax.integer_pow). The remainder mathematics depends only on p.

Binomials are exact rationals of the stored binary exponent, rounded once;
the native real cube root uses the exact rational exponent 1/3.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from numbers import Integral

import numpy as np

# Native JAX function -> the only exponent it computes (None: any).
NATIVE_EXPONENTS = {
    "pow": None,
    "ipow": None,
    "sqrt": 0.5,
    "rsqrt": -0.5,
    "cbrt": 1 / 3,
    "reciprocal": -1.0,
}

# |t| <= t_series, t = (x - c)/c, uses the binomial-tail series of B_{p,d}(t). The
# subtraction away from the center cancels about binom(p, d) t**d of unit terms,
# so float32 keeps the series to |t| = 1/2; float64 affords the cancellation.
_T_SERIES = {np.dtype("float32"): 0.5, np.dtype("float64"): 0.25}
# Series length cap; exponents whose tail needs more terms are rejected.
_MAX_TERMS = 64
# Nonnegative integer exponents up to this use the finite binomial polynomial.
_MAX_POLYNOMIAL = 16

# Outward widening in multiples of eps. Series and polynomial: of the weighted
# magnitudes sum (1 + j)*|b_j|*|t|**j (Horner rounding plus the rounding of t).
# Away from the center: a safety factor on the first-order error model, which
# already counts one eps per operation. Scale: pow(c, p - d) and the product.
# Roots: relative, for the cancellation-free identities.
_K_SERIES = 8
_K_AWAY = 2
_K_SCALE = 8
_K_ROOT = 64


def binomial(p: float | Fraction, k: int) -> Fraction:
    """binom(p, k) = p (p - 1) ... (p - k + 1) / k!, exactly, for the stored p."""
    value = Fraction(1)
    for i in range(k):
        value *= Fraction(p) - i
    return value / math.factorial(k)


@dataclass(frozen=True)
class PowPlan:
    """Static formulas and constants for one exponent, native chain, degree and dtype."""

    exponent: float | int
    native: str
    degree: int
    # "constant": 0 <= p <= d is an integer, I_d = {binom(p, d)} on every domain.
    # "polynomial": integer d < p <= _MAX_POLYNOMIAL, the finite quotient in z.
    # "sqrt", "rsqrt", "cbrt", "reciprocal": cancellation-free identities.
    # "general": series near the center, expm1(p*log(x/c)) away from it.
    # "derivative": derivative-image enclosure for large integer exponents.
    kind: str
    top: float  # binom(p, d), the center limit of B_{p,d}
    lower: tuple[float, ...]  # binom(p, i) for 1 <= i < d
    series: tuple[float, ...]  # binom(p, d + j): B_{p,d}(t) = sum_j series[j] t**j
    weights: tuple[float, ...]  # (1 + j)*|series[j]|
    t_series: float  # series radius in t
    tail: float  # absolute bound on the truncated series tail for |t| <= t_series
    increasing: bool  # f^(d) increasing for x > 0
    # f^(d) increasing for x < 0, or None where negative arguments are invalid.
    negative_increasing: bool | None
    # Domain rule: "all", "nonnegative_or_nonpositive" (a >= 0 or b <= 0),
    # "sign_consistent" (a > 0 or b < 0), "sqrt" (a >= 0, c > 0), "positive" (a > 0).
    domain: str


def _series_terms(
    p: float | Fraction,
    degree: int,
    eps: float,
    tau: float,
    max_terms: int = _MAX_TERMS,
) -> tuple[int, float]:
    """Fewest terms J whose tail sum_{j>=J} |b_j| tau**j is below eps/64 of min |B|.

    By the mean value theorem B(t) = binom(p, d)*(1 + s)**(p - d) for some s
    between 0 and t, which bounds |B| from below on |t| <= tau. Consecutive terms
    have ratio rho_j = |p - d - j|/(d + j + 1), monotone towards 1 for large j, so
    beyond the last explicit term the tail is geometric with ratio max(rho, 1)*tau.
    """
    center_magnitude = abs(float(binomial(p, degree)))
    min_magnitude = center_magnitude * min((1 - tau) ** (p - degree), (1 + tau) ** (p - degree))
    explicit_terms = 4 * _MAX_TERMS
    tail_ratio = max(abs(p - degree - explicit_terms) / (degree + explicit_terms + 1), 1.0) * tau
    if tail_ratio >= 1:
        raise NotImplementedError(f"pow exponent {p} exceeds the series setup range")
    terms = [abs(float(binomial(p, degree + j))) * tau**j for j in range(explicit_terms + 1)]
    geometric_tail = terms[explicit_terms] * tail_ratio / (1 - tail_ratio)
    for count in range(1, max_terms + 1):
        tail = sum(terms[count:explicit_terms]) + terms[explicit_terms] + geometric_tail
        if tail <= eps / 64 * min_magnitude:
            return count, 2 * tail
    raise NotImplementedError(
        f"pow exponent {p} needs more than {max_terms} series terms at degree {degree}"
    )


def validate(exponent: float | int, native: str, dtype) -> float | int:
    """Check the exponent against the native function and dtype."""
    if native not in NATIVE_EXPONENTS:
        raise ValueError(f"Unknown native pow function {native!r}")
    if np.dtype(dtype) not in _T_SERIES:
        raise TypeError(f"pow needs float32 or float64, got {np.dtype(dtype)}")
    if native == "ipow":
        if isinstance(exponent, bool) or not isinstance(exponent, Integral):
            raise TypeError(f"ipow exponent must be an integer, got {exponent!r}")
        return int(exponent)
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float, np.floating)):
        raise TypeError(f"pow exponent must be a real number, got {exponent!r}")
    p = float(exponent)
    if not math.isfinite(p):
        raise ValueError(f"pow exponent must be finite, got {p}")
    required = NATIVE_EXPONENTS[native]
    if required is not None and p != required:
        raise ValueError(f"Native {native} computes exponent {required}, got {p}")
    if native == "pow" and float(np.dtype(dtype).type(p)) != p:
        # lax.pow would round the exponent: the enclosed function differs from x**p.
        raise ValueError(f"pow exponent {p} is not representable in {np.dtype(dtype)}")
    return p


@lru_cache(maxsize=None, typed=True)
def plan(exponent: float | int, native: str, degree: int, dtype: np.dtype) -> PowPlan:
    dtype = np.dtype(dtype)
    p = validate(exponent, native, dtype)
    if degree not in (1, 2, 3):
        raise NotImplementedError(f"pow supports degrees 1-3, got {degree}")
    eps = float(np.finfo(dtype).eps)
    is_integer = native == "ipow" or p.is_integer()
    mathematical_exponent = Fraction(1, 3) if native == "cbrt" else Fraction(p)
    derivative_product = math.prod(mathematical_exponent - j for j in range(degree + 1))
    try:
        top = float(binomial(mathematical_exponent, degree))
        lower = tuple(float(binomial(mathematical_exponent, i)) for i in range(1, degree))
    except OverflowError as error:
        raise NotImplementedError(
            f"pow exponent {p} exceeds the coefficient setup range"
        ) from error
    series, tail = (), 0.0
    if is_integer and 0 <= p <= degree:
        kind, domain = "constant", "all"
    elif native == "ipow" and (p > _MAX_POLYNOMIAL or p < -4):
        # The integral Taylor remainder is a positive weighted average of
        # f^(d)/d!. Use its image when a finite quotient or short series is
        # unavailable, including large integer exponents.
        kind, domain = "derivative", "all" if p >= 0 else "sign_consistent"
    elif is_integer and degree < p <= _MAX_POLYNOMIAL:
        kind = "polynomial"
        series = tuple(float(binomial(p, degree + j)) for j in range(int(p) - degree + 1))
        # f^(d+1) = product * x**(p - d - 1): an even power keeps one sign through zero.
        domain = "all" if (int(p) - degree - 1) % 2 == 0 else "nonnegative_or_nonpositive"
    else:
        # A rounded binary exponent 1/3 computes a different function from the
        # exact real cube root, including on positive arguments.
        kind = (
            "cbrt"
            if native == "cbrt"
            else {0.5: "sqrt", -0.5: "rsqrt", -1.0: "reciprocal"}.get(p, "general")
        )
        if kind == "general":
            try:
                count, tail = _series_terms(p, degree, eps, _T_SERIES[dtype])
            except OverflowError as error:
                raise NotImplementedError(
                    f"pow exponent {p} exceeds the series setup range"
                ) from error
            series = tuple(float(binomial(p, degree + j)) for j in range(count))
        if is_integer or native == "cbrt":
            domain = "sign_consistent"
        else:
            domain = "sqrt" if kind == "sqrt" else "positive"
    # On x < 0, x**(p - d - 1) has the sign of its parity: (p - d - 1) for an integer
    # p, and the numerator 1 - 3(d + 1) of the real cube root's exponent.
    if domain in ("all", "nonnegative_or_nonpositive", "sign_consistent"):
        parity = int(p) - degree - 1 if is_integer else 1 - 3 * (degree + 1)
        negative_increasing = (derivative_product > 0) != (parity % 2 == 1)
    else:
        negative_increasing = None
    return PowPlan(
        exponent=p,
        native=native,
        degree=degree,
        kind=kind,
        top=top,
        lower=lower,
        series=series,
        weights=tuple((1 + j) * abs(coefficient) for j, coefficient in enumerate(series)),
        t_series=_T_SERIES[dtype],
        tail=tail,
        increasing=derivative_product > 0,
        negative_increasing=negative_increasing,
        domain=domain,
    )


@cache
def inverse_parameters(exponent: float, native: str, dtype: np.dtype):
    """Outward adjacent floats for the four constants in the inverse transfer."""
    p = Fraction(1, 3) if native == "cbrt" else Fraction(exponent)
    scalar = np.dtype(dtype).type

    def endpoints(value):
        rounded = scalar(float(value))
        if not np.isfinite(rounded):
            raise OverflowError
        stored = Fraction(float(rounded))
        low = np.nextafter(rounded, scalar(-np.inf)) if stored > value else rounded
        high = np.nextafter(rounded, scalar(np.inf)) if stored < value else rounded
        if not (np.isfinite(low) and np.isfinite(high)):
            raise OverflowError
        return float(low), float(high)

    try:
        return tuple(endpoints(v) for v in (p, (1 - p) / 2, 1 / p - 2, 1 - 1 / p))
    except OverflowError:
        return None


@cache
def stationary_series(exponent, dtype):
    """Dimensionless second ratio series and its derivative."""
    radius = _T_SERIES[dtype]
    # The reverse ratio of f' uses p-1, which can need more terms than
    # the supported exponent p. Use the same tail criterion for both.
    count, _ = _series_terms(exponent, 2, float(np.finfo(dtype).eps), radius, 2 * _MAX_TERMS)
    exact = tuple(binomial(exponent, 2 + i) for i in range(count + 1))
    return radius, tuple(map(float, exact)), tuple(float(i * b) for i, b in enumerate(exact) if i)

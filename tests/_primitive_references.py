"""Per-primitive references for the shared enclosure tests.

Each PrimitiveReference names two references (AGENTS.md): the mathematical
function, evaluated in mpmath through cancellation-free identities that are
independent of the production formulas, and the native JAX function whose
forward/JVP values the fixed coefficients must match. Generic rules below read
only these fields; no primitive is special-cased by name.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from mpmath import mp


@dataclass(frozen=True, eq=False)
class PrimitiveReference:
    name: str
    math: Callable  # f(x), mpmath
    native: Callable  # JAX implementation the fixed coefficients follow
    coefficients: Callable  # c -> (f^(k)(c)/k! for k = 0..3), without cancellation
    difference: Callable  # (c, x) -> f(x) - f(c) by an exact identity
    extrema: Mapping[int, tuple]  # degree d -> zeros of f^(d+1), where f^(d) can turn
    period: mp.mpf | None = None  # extrema repeat with this period
    # (a, b) -> extremum p of f'' with f''(p + u) even and monotone in |u| on a
    # window containing [a, b], else None: Theorem 2 at degree 2.
    hessian_peak: Callable | None = None
    increasing: bool = True
    reflect: Callable | None = None  # (R(-c, -x), d) -> R(c, x); used for c > 0


def softplus(x):
    return max(x, 0) + mp.log1p(mp.exp(-abs(x)))


def sigmoid(x):
    return 1 / (1 + mp.exp(-x))


def _tanh_difference(c, x):
    """tanh(x) - tanh(c) = sinh(x - c)/(cosh(x)*cosh(c)), without cancellation at any scale."""
    return mp.sinh(x - c) / (mp.cosh(x) * mp.cosh(c))


def _softplus_coefficients(c):
    # s*(1-s) = sigmoid(c)*sigmoid(-c) and 1 - 2s = -tanh(c/2), without cancellation.
    d = sigmoid(c) * sigmoid(-c)
    return (softplus(c), sigmoid(c), d / 2, -d * mp.tanh(c / 2) / 6)


def _tanh_coefficients(c):
    # S = sech(c)**2 directly, never 1 - tanh(c)**2, which cancels in the tails.
    t, d = mp.tanh(c), mp.sech(c) ** 2
    return (t, d, -t * d, -d * (3 * d - 2) / 3)


def _sigmoid_coefficients(c):
    d = sigmoid(c) * sigmoid(-c)
    return (sigmoid(c), d, -d * mp.tanh(c / 2) / 2, d * (1 - 6 * d) / 6)


# atanh(1/sqrt(3)) zeroes 1 - 3*tanh**2; sigmoid(x) = (1 + tanh(x/2))/2 doubles it to acosh(2).
# Computed well above the 160-200 digits the checks use: module import runs at
# mpmath's default 15 digits, which even negation would round to.
with mp.workdps(400):
    _ALPHA = mp.atanh(1 / mp.sqrt(3))
    _TANH_TURNS = (-_ALPHA, _ALPHA)
    _SIGMOID_TURNS = (-2 * _ALPHA, 2 * _ALPHA)
    # atanh(sqrt(2/3)) zeroes 3*tanh**2 - 2, the nonzero turning points of tanh's third derivative.
    _BETA = mp.atanh(mp.sqrt(mp.mpf(2) / 3))
    _TANH_CUBIC_TURNS = (-_BETA, mp.mpf(0), _BETA)
    _SIGMOID_CUBIC_TURNS = (-2 * _BETA, mp.mpf(0), 2 * _BETA)

SOFTPLUS = PrimitiveReference(
    "softplus",
    softplus,
    jax.nn.softplus,
    _softplus_coefficients,
    # 1 + e^x = (1 + e^c)(1 + sigmoid(c)*expm1(x - c)).
    lambda c, x: mp.log1p(sigmoid(c) * mp.expm1(x - c)),
    extrema={1: (), 2: (mp.mpf(0),), 3: _SIGMOID_TURNS},
    # f'' = sigmoid*(1 - sigmoid) is even and decreasing on [0, inf).
    hessian_peak=lambda a, b: mp.mpf(0),
    # softplus(x) = x + softplus(-x): for c > 0, sigmoid(c) -> 1 and subtracting
    # sigmoid(c)*z would cancel exponentially many digits.
    reflect=lambda value, d: 1 - value if d == 1 else (-1) ** d * value,
)
TANH = PrimitiveReference(
    "tanh",
    mp.tanh,
    jnp.tanh,
    _tanh_coefficients,
    _tanh_difference,
    extrema={1: (mp.mpf(0),), 2: _TANH_TURNS, 3: _TANH_CUBIC_TURNS},
)
SIGMOID = PrimitiveReference(
    "sigmoid",
    sigmoid,
    jax.nn.sigmoid,
    _sigmoid_coefficients,
    lambda c, x: _tanh_difference(c / 2, x / 2) / 2,
    extrema={1: (mp.mpf(0),), 2: _SIGMOID_TURNS, 3: _SIGMOID_CUBIC_TURNS},
)
EXP = PrimitiveReference(
    "exp",
    mp.exp,
    jnp.exp,
    lambda c: tuple(mp.exp(c) / mp.factorial(k) for k in range(4)),
    lambda c, x: mp.exp(c) * mp.expm1(x - c),
    extrema={1: (), 2: (), 3: ()},
)


def _periodic_peak(base):
    """Extremum p = base + k*pi of f'' nearest the midpoint, if [a, b] lies in [p - pi, p + pi].

    Translated by p and possibly negated, the Hessian of sin or cos is cos(u):
    even, and decreasing on [0, pi].
    """

    def peak(a, b):
        p = base + _PI * mp.nint(((a + b) / 2 - base) / _PI)
        return p if p - _PI <= a and b <= p + _PI else None

    return peak


with mp.workdps(400):
    _PI, _HALF_PI = +mp.pi, mp.pi / 2

SIN = PrimitiveReference(
    "sin",
    mp.sin,
    jnp.sin,
    lambda c: (mp.sin(c), mp.cos(c), -mp.sin(c) / 2, -mp.cos(c) / 6),
    lambda c, x: 2 * mp.cos((x + c) / 2) * mp.sin((x - c) / 2),
    extrema={1: (mp.mpf(0),), 2: (_HALF_PI,)},
    period=_PI,
    hessian_peak=_periodic_peak(_HALF_PI),
    increasing=False,
)
COS = PrimitiveReference(
    "cos",
    mp.cos,
    jnp.cos,
    lambda c: (mp.cos(c), -mp.sin(c), -mp.cos(c) / 2, mp.sin(c) / 6),
    lambda c, x: -2 * mp.sin((x + c) / 2) * mp.sin((x - c) / 2),
    extrema={1: (_HALF_PI,), 2: (mp.mpf(0),)},
    period=_PI,
    hessian_peak=_periodic_peak(mp.mpf(0)),
    increasing=False,
)
PRIMITIVES = {p.name: p for p in (SOFTPLUS, TANH, SIGMOID, EXP, SIN, COS)}

# Periodic turning points kept per region: consecutive ones alternate between
# maxima and minima of f^(d), so a few at each end already give its range.
_MAX_TURNS = 8


def turning_points(spec: PrimitiveReference, degree: int, lower, upper) -> list:
    """Zeros of f^(degree+1) strictly inside (lower, upper), periodic ones capped."""
    a, b = mp.mpf(lower), mp.mpf(upper)
    if spec.period is None:
        return [p for p in spec.extrema[degree] if a < p < b]
    points = []
    for base in spec.extrema[degree]:
        first = int(mp.floor((a - base) / spec.period)) + 1
        last = int(mp.ceil((b - base) / spec.period)) - 1
        ks = range(first, last + 1)
        if len(ks) > _MAX_TURNS:
            ks = [*ks[: _MAX_TURNS // 2], *ks[-_MAX_TURNS // 2 :]]
        points += [base + k * spec.period for k in ks]
    return sorted(p for p in points if a < p < b)


def remainder_ratio(spec: PrimitiveReference, center, endpoint, degree: int):
    """(f(x) - T_{degree-1}(x; c)) / (x - c)**degree, with its limit at x = c.

    f(x) - f(c) comes from an exact identity, so tails keep every digit.
    Subtracting the Taylor terms then cancels about 2*log10(1/|x - c|) digits,
    which are added to the working precision of the caller.
    """
    c, x = mp.mpf(center), mp.mpf(endpoint)
    if spec.reflect is not None and c > 0:
        return spec.reflect(remainder_ratio(spec, -c, -x, degree), degree)
    z = x - c
    if not z:
        return spec.coefficients(c)[degree]
    with mp.workdps(mp.dps + 20 + 2 * max(0, int(-mp.log10(abs(z))))):
        a = spec.coefficients(c)
        value = (spec.difference(c, x) - sum(a[i] * z**i for i in range(1, degree))) / z**degree
    return +value


def _theorem2_peak(spec: PrimitiveReference, degree: int, lower, upper):
    if degree != 2 or spec.hessian_peak is None:
        return None
    return spec.hessian_peak(lower, upper)


def critical_points(spec: PrimitiveReference, degree: int, center, lower, upper):
    """Interior points where the remainder ratio is extremal or changes regime.

    Theorem 2: the extremum at the center reflected about the Hessian peak p,
    clip(2p - center). Otherwise the turning points of f^(degree) inside the region.
    """
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    if (p := _theorem2_peak(spec, degree, a, b)) is not None:
        return [min(max(2 * p - c, a), b)]
    return turning_points(spec, degree, a, b)


def top_coefficient_reference(spec: PrimitiveReference, degree: int, center, lower, upper):
    """Reference interval for the top coefficient and the rule that produced it.

    Theorem 2 of Streeter & Dillon at degree 2 where the Hessian is even and
    monotone about a peak on a window containing the region (softplus: every
    region; sin/cos: within pi of an extremum of f''), sharp there. Otherwise their Corollary 1: where f^(degree) has no
    turning point in the region it is monotone and the endpoint ratios are the
    sharp interval; else (1/degree!) times the exact range of f^(degree), which
    is a valid but not sharp interval. Assumes lower <= center <= upper.
    """
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    ratio = lambda x: remainder_ratio(spec, c, x, degree)
    if (p := _theorem2_peak(spec, degree, a, b)) is not None:
        values = [ratio(x) for x in (a, b, min(max(2 * p - c, a), b))]
        return min(values), max(values), "Theorem 2"
    inside = critical_points(spec, degree, c, a, b)
    if not inside:
        ends = (ratio(a), ratio(b))
        return min(ends), max(ends), "monotone endpoint ratios"
    values = [spec.coefficients(p)[degree] for p in (a, b, *inside)]
    return min(values), max(values), f"f^({degree})/{degree}! range"

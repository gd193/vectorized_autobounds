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
    even_hessian: bool = False  # f'' even and decreasing on [0, inf): Theorem 2 at degree 2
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
    even_hessian=True,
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
PRIMITIVES = {p.name: p for p in (SOFTPLUS, TANH, SIGMOID, EXP)}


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


def _theorem2(spec: PrimitiveReference, degree: int) -> bool:
    return spec.even_hessian and degree == 2


def critical_points(spec: PrimitiveReference, degree: int, center, lower, upper):
    """Interior points where the remainder ratio is extremal or changes regime.

    Theorem 2: the maximum at clip(-center). Otherwise the turning points of
    f^(degree) inside the region.
    """
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    if _theorem2(spec, degree):
        return [min(max(-c, a), b)]
    return [p for p in spec.extrema[degree] if a < p < b]


def top_coefficient_reference(spec: PrimitiveReference, degree: int, center, lower, upper):
    """Reference interval for the top coefficient and the rule that produced it.

    Theorem 2 of Streeter & Dillon for an even-symmetric Hessian at degree 2,
    sharp on every region. Otherwise their Corollary 1: where f^(degree) has no
    turning point in the region it is monotone and the endpoint ratios are the
    sharp interval; else (1/degree!) times the exact range of f^(degree), which
    is a valid but not sharp interval. Assumes lower <= center <= upper.
    """
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    ratio = lambda x: remainder_ratio(spec, c, x, degree)
    if _theorem2(spec, degree):
        return min(ratio(a), ratio(b)), ratio(min(max(-c, a), b)), "Theorem 2"
    inside = critical_points(spec, degree, c, a, b)
    if not inside:
        ends = (ratio(a), ratio(b))
        return min(ends), max(ends), "monotone endpoint ratios"
    values = [spec.coefficients(p)[degree] for p in (a, b, *inside)]
    return min(values), max(values), f"f^({degree})/{degree}! range"

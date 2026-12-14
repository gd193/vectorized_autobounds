"""Per-primitive references for the shared enclosure tests.

Each PrimitiveReference names two references (AGENTS.md): the mathematical
function, evaluated in mpmath through cancellation-free identities that are
independent of the production formulas, and the native JAX function whose
forward/JVP values the fixed coefficients must match. Generic rules below read
only these fields; no primitive is special-cased by name.
"""

import functools
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from itertools import pairwise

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
    # Degree d -> zeros of f^(d+1), where f^(d) can turn; degree 0 (zeros of f')
    # only for primitives that are not monotone.
    extrema: Mapping[int, tuple]
    period: mp.mpf | None = None  # extrema repeat with this period
    # Used by affine composition references. Scalar quadratics independently
    # isolate the contacts, even inside such a window.
    # (a, b) -> extremum p of f'' with f''(p + u) even and monotone in |u| on a
    # window containing [a, b], else None: Theorem 2 at degree 2.
    hessian_peak: Callable | None = None
    increasing: bool = True  # monotone; else extrema[0] lists where f turns
    reflect: Callable | None = None  # (R(-c, -x), d) -> R(c, x); used for c > 0
    # Catalog primitive and static parameters, when they differ from (name, ()).
    primitive: str | None = None
    params: tuple[tuple[str, Hashable], ...] = ()
    # Open interval where generic checks may sample; its extrema lists cover it.
    domain: tuple[float, float] = (-float("inf"), float("inf"))
    # Generic checks built around 0 (dispatch, end-to-end graphs) shift by this.
    origin: float = 0.0

    def __post_init__(self) -> None:
        if self.primitive is None:
            object.__setattr__(self, "primitive", self.name)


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


def swish(x):
    return x * sigmoid(x)


def _swish_coefficients(c):
    # swish = x*sigmoid gives f^(k)/k! = c*s_k + s_(k-1) from the sigmoid coefficients s_k.
    s = _sigmoid_coefficients(c)
    return (c * s[0], c * s[1] + s[0], c * s[2] + s[1], c * s[3] + s[2])


def _swish_turns(g, seeds):
    """Zeros of f^(d+1) = d_s*g(x), with d_s = sigmoid(x)*sigmoid(-x) > 0, near seeds."""
    return tuple(mp.findroot(g, mp.mpf(seed)) for seed in seeds)


# With u = -tanh(x/2) and d_s = sigmoid(x)*sigmoid(-x): f'' = d_s*(2 + x*u),
# f''' = d_s*(3*u + x*(1 - 6*d_s)) and f'''' = d_s*(4*(1 - 6*d_s) + x*u*(1 - 12*d_s)).
with mp.workdps(400):
    _u = lambda x: -mp.tanh(x / 2)
    _d = lambda x: sigmoid(x) * sigmoid(-x)
    # f' = sigmoid(x)*(1 + x*sigmoid(-x)): the minimum of swish.
    _SWISH_MINIMUM = (mp.findroot(lambda x: 1 + x * sigmoid(-x), mp.mpf(-1.2785)),)
    _SWISH_TURNS = _swish_turns(lambda x: 2 + x * _u(x), (-2.3994, 2.3994))
    _SWISH_HESSIAN_TURNS = _swish_turns(
        lambda x: 3 * _u(x) + x * (1 - 6 * _d(x)), (-3.4358, 0.0, 3.4358)
    )
    _SWISH_CUBIC_TURNS = _swish_turns(
        lambda x: 4 * (1 - 6 * _d(x)) + x * _u(x) * (1 - 12 * _d(x)),
        (-4.4292, -1.0320, 1.0320, 4.4292),
    )
    # f'' is even and decreasing on [0, b]: Theorem 2 about 0 inside [-b, b].
    _SWISH_HESSIAN_WINDOW = _SWISH_HESSIAN_TURNS[-1]

SWISH = PrimitiveReference(
    "swish",
    swish,
    jax.nn.silu,
    _swish_coefficients,
    # x*s(x) - c*s(c) = (x - c)*s(x) + c*(s(x) - s(c)).
    lambda c, x: (x - c) * sigmoid(x) + c * _tanh_difference(c / 2, x / 2) / 2,
    extrema={0: _SWISH_MINIMUM, 1: _SWISH_TURNS, 2: _SWISH_HESSIAN_TURNS, 3: _SWISH_CUBIC_TURNS},
    hessian_peak=lambda a, b: (
        mp.mpf(0) if abs(a) <= _SWISH_HESSIAN_WINDOW and abs(b) <= _SWISH_HESSIAN_WINDOW else None
    ),
    increasing=False,
    # swish(x) = x + swish(-x), as for softplus.
    reflect=lambda value, d: 1 - value if d == 1 else (-1) ** d * value,
)


def _real_power(p, odd_root: bool):
    """x**p for x > 0; for the odd real cube root also on negative x."""
    if odd_root:
        return lambda x: mp.sign(x) * mp.cbrt(abs(x))
    return lambda x: mp.power(x, p)


def _pow_reference(name, exponent, native, native_function):
    """Power references with Taylor coefficients binom(p, k) c**(p - k).

    The exponent is exact: mpmath reads the stored binary float, except the
    real cube root, whose function is the exact x**(1/3).
    """
    with mp.workdps(400):
        p = mp.mpf(1) / 3 if native == "cbrt" else mp.mpf(exponent)
    power = _real_power(p, native == "cbrt")
    n = int(exponent) if float(exponent).is_integer() and exponent >= 0 else None

    def coefficient(c, k):
        if n is None:
            return mp.binomial(p, k) * power(c) / c**k
        # binom(n, k) = 0 for k > n: those terms vanish even at c = 0.
        return mp.binomial(n, k) * c ** (n - k) if k <= n else mp.mpf(0)

    def coefficients(c):
        return tuple(coefficient(c, k) for k in range(4))

    def difference(c, x):
        if n is not None:  # (x - c) * sum x**(n-1-i) c**i, defined through zero.
            return (x - c) * sum(x ** (n - 1 - i) * c**i for i in range(n))
        # x**p - c**p = c**p * expm1(p*log1p((x - c)/c)), exact at every separation.
        return power(c) * mp.expm1(p * mp.log1p((x - c) / c))

    return PrimitiveReference(
        name,
        power,
        native_function,
        coefficients,
        difference,
        # Only nonnegative integer powers are smooth across zero. Their
        # derivative of order d+1 changes sign there for odd n-d-1 > 0.
        extrema={
            d: (mp.mpf(0),) if n is not None and n > d + 1 and (n - d) % 2 == 0 else ()
            for d in (0, 1, 2, 3)
        },
        increasing=n is None or n == 0 or n % 2 != 0,
        primitive="ipow" if native == "ipow" else "pow",
        params=(("exponent", exponent),)
        if native == "ipow"
        else (("exponent", exponent), ("native", native)),
        domain=(float("-inf") if native == "ipow" and n is not None else 0.0, float("inf")),
        origin=5.0,
    )


def _jax_power(p):
    # A Python float exponent: the jaxpr literal pow_p binds, as in x**p.
    return lambda x: x**p


SQRT = _pow_reference("sqrt", 0.5, "sqrt", jnp.sqrt)
RSQRT = _pow_reference("rsqrt", -0.5, "rsqrt", jax.lax.rsqrt)
CBRT = _pow_reference("cbrt", 1 / 3, "cbrt", jnp.cbrt)
RECIPROCAL = _pow_reference("reciprocal", -1.0, "reciprocal", jnp.reciprocal)
NATIVE_POWERS = (SQRT, RSQRT, CBRT, RECIPROCAL)
# Static pow_p exponents, each representable in float32: the sqrt identities
# under pow's chain, a fractional power, the reciprocal, polynomial integer
# powers (exact top coefficients from degree 2 and 3) and float32(1/3).
POWERS = [
    _pow_reference(name, p, "pow", _jax_power(p))
    for name, p in [
        ("pow_half", 0.5),
        ("pow_5_2", 2.5),
        ("pow_m1", -1.0),
        ("pow_m5_2", -2.5),
        ("pow_2", 2.0),
        ("pow_3", 3.0),
        ("pow_third", 0.3333333432674408),
    ]
]


INTEGER_POWERS = [
    _pow_reference(
        f"ipow_{name}", exponent, "ipow", lambda x, n=exponent: jax.lax.integer_pow(x, n)
    )
    for name, exponent in (("0", 0), ("1", 1), ("2", 2), ("4", 4), ("7", 7), ("m2", -2), ("m3", -3))
]


def gelu(x):
    return x * mp.ncdf(x)


def _gelu_coefficients(c):
    # f' = Phi + x*phi, f'' = (2 - x**2)*phi, f''' = x*(x**2 - 4)*phi.
    p = mp.npdf(c)
    return (gelu(c), mp.ncdf(c) + c * p, (2 - c**2) * p / 2, c * (c**2 - 4) * p / 6)


def _cdf_difference(c, x):
    """Phi(x) - Phi(c) from the erfc tails on one side of 0, without cancellation."""
    if c > 0 and x > 0:
        return (mp.erfc(c / mp.sqrt(2)) - mp.erfc(x / mp.sqrt(2))) / 2
    return (mp.erfc(-x / mp.sqrt(2)) - mp.erfc(-c / mp.sqrt(2))) / 2


with mp.workdps(400):
    # f' = Phi(x) + x*phi(x): the minimum of gelu.
    _GELU_MINIMUM = (mp.findroot(lambda x: mp.ncdf(x) + x * mp.npdf(x), mp.mpf(-0.7518)),)
    _GELU_TURNS = (-mp.sqrt(2), mp.sqrt(2))
    _GELU_HESSIAN_TURNS = (mp.mpf(-2), mp.mpf(0), mp.mpf(2))
    # Zeros of f'''' = (-x**4 + 7*x**2 - 4)*phi: x**2 = (7 -/+ sqrt(33))/2.
    _c1, _c2 = (mp.sqrt((7 + s * mp.sqrt(33)) / 2) for s in (-1, 1))
    _GELU_CUBIC_TURNS = (-_c2, -_c1, _c1, _c2)

GELU = PrimitiveReference(
    "gelu",
    gelu,
    functools.partial(jax.nn.gelu, approximate=False),
    _gelu_coefficients,
    # x*Phi(x) - c*Phi(c) = (x - c)*Phi(x) + c*(Phi(x) - Phi(c)).
    lambda c, x: (x - c) * mp.ncdf(x) + c * _cdf_difference(c, x),
    extrema={0: _GELU_MINIMUM, 1: _GELU_TURNS, 2: _GELU_HESSIAN_TURNS, 3: _GELU_CUBIC_TURNS},
    # f'' = (2 - x**2)*phi is even and decreasing on [0, 2]: Theorem 2 about 0.
    hessian_peak=lambda a, b: mp.mpf(0) if abs(a) <= 2 and abs(b) <= 2 else None,
    increasing=False,
    # gelu(x) = x + gelu(-x), as for swish.
    reflect=lambda value, d: 1 - value if d == 1 else (-1) ** d * value,
)


LOG = PrimitiveReference(
    "log",
    mp.log,
    jnp.log,
    lambda c: (mp.log(c), 1 / c, -1 / (2 * c**2), 1 / (3 * c**3)),
    # log(x) - log(c) = log1p((x - c)/c), without cancellation for x near c.
    lambda c, x: mp.log1p((x - c) / c),
    # f^(d) = (-1)**(d-1)*(d-1)!/x**d is monotone on (0, inf): Theorem 1 everywhere.
    extrema={1: (), 2: (), 3: ()},
    domain=(0.0, float("inf")),
    origin=4.0,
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
    extrema={0: (_HALF_PI,), 1: (mp.mpf(0),), 2: (_HALF_PI,), 3: (mp.mpf(0),)},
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
    extrema={0: (mp.mpf(0),), 1: (_HALF_PI,), 2: (mp.mpf(0),), 3: (_HALF_PI,)},
    period=_PI,
    hessian_peak=_periodic_peak(mp.mpf(0)),
    increasing=False,
)
PRIMITIVES = {
    p.name: p
    for p in (
        SOFTPLUS,
        TANH,
        SIGMOID,
        EXP,
        SIN,
        COS,
        SWISH,
        LOG,
        GELU,
        *NATIVE_POWERS,
        *POWERS,
        *INTEGER_POWERS,
    )
}

# Periodic turning points kept per region: consecutive ones alternate between
# maxima and minima of f^(d), so a few at each end already give its range.
_MAX_TURNS = 8


def turning_points(spec: PrimitiveReference, degree: int, lower, upper, *, exhaustive=False) -> list:
    """Zeros of f^(degree+1). Only derivative-range rules may cap periodic turns."""
    a, b = mp.mpf(lower), mp.mpf(upper)
    if spec.period is None:
        return [p for p in spec.extrema[degree] if a < p < b]
    points = []
    for base in spec.extrema[degree]:
        first = int(mp.floor((a - base) / spec.period)) + 1
        last = int(mp.ceil((b - base) / spec.period)) - 1
        ks = range(first, last + 1)
        if not exhaustive and degree != 2 and len(ks) > _MAX_TURNS:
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


def _monotone_roots(fun, knots):
    """Isolate a root on each monotone piece, including stationary knot zeros."""
    values = [fun(x) for x in knots]
    roots = [x for x, y in zip(knots, values, strict=True) if y == 0]
    for i, (l, r) in enumerate(pairwise(knots)):
        if values[i] * values[i + 1] >= 0:
            continue
        # Keep the same precision as the cached center derivative throughout.
        # At a saturated tail a precision change can turn an endpoint zero
        # into a sign change. 96 halvings resolve the stored FP64 witnesses.
        for _ in range(96):
            mid = (l + r) / 2
            y = fun(mid)
            if y == 0:
                l = r = mid
                break
            if (y < 0) == (values[i] < 0):
                l = mid
            else:
                r = mid
        roots.append((l + r) / 2)
    return sorted(roots)


@functools.cache
def _quadratic_contacts(spec: PrimitiveReference, c, a, b, dps: int):
    """Independently isolate stationary quotients via N''=(x-c)f'''(x).

    Use every third-derivative zero to partition N', then every zero of N'
    to partition N. The center is a known root of both, including for a
    one-sided interval. It is harmless to sample the continuous limit there.
    """
    turns = turning_points(spec, 2, a, b)
    if not turns:
        return ()
    if spec.reflect is not None and c > 0:
        return tuple(-x for x in _quadratic_contacts(spec, -c, -b, -a, dps))
    with mp.workdps(dps):
        slope = spec.coefficients(c)[1]

        def derivative(x):
            _, dx, half_second, _ = spec.coefficients(x)
            return 2 * (x - c) * half_second - dx + slope

        def numerator(x):
            return (x - c) * (spec.coefficients(x)[1] + slope) - 2 * spec.difference(c, x)

        knots = sorted({a, b, c, *turns})
        extrema = _monotone_roots(derivative, knots)
        roots = _monotone_roots(numerator, sorted({a, b, c, *extrema}))
        return tuple(x for x in roots if a < x < b and x != c)


def critical_points(spec: PrimitiveReference, degree: int, center, lower, upper):
    """Interior contacts for quadratics, derivative turns for other degrees."""
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    if degree == 2:
        return list(_quadratic_contacts(spec, c, a, b, mp.dps))
    return turning_points(spec, degree, a, b)


def top_coefficient_reference(spec: PrimitiveReference, degree: int, center, lower, upper):
    """Sharp quadratic quotient hull, or the prescribed rule for degrees one and three."""
    c, a, b = mp.mpf(center), mp.mpf(lower), mp.mpf(upper)
    inside = critical_points(spec, degree, c, a, b)
    if degree == 2:
        values = [remainder_ratio(spec, c, x, degree) for x in (a, b, c, *inside)]
        return min(values), max(values), "stationary quotient hull"
    if not inside:
        ends = [remainder_ratio(spec, c, x, degree) for x in (a, b)]
        return min(ends), max(ends), "monotone endpoint ratios"
    values = [spec.coefficients(p)[degree] for p in (a, b, *inside)]
    return min(values), max(values), f"f^({degree})/{degree}! range"


def _quadratic_preimages(s, a, delta):
    """Solve s*z + a*z² = delta, retaining a double contact once."""
    if not a:
        return [delta / s] if s else []
    disc = s**2 + 4 * a * delta
    if disc < 0:
        return []
    if not disc:
        return [-s / (2 * a)]
    q = -(s + (mp.sqrt(disc) if s >= 0 else -mp.sqrt(disc))) / 2
    return [q / a, -delta / q]


def _moving_contacts(spec, c, s, a, left, right):
    """Isolate stationary quotients on a monotone, feasible quadratic arc.

    For the smooth activations, f'''/f'' decreases on each curvature
    interval. Hence L*f''' + 6*a*f'' has at most one crossing there,
    L=(s+2*a*z)². Split N' at those roots and N at the roots of N'.
    """
    p = spec.coefficients(c)[1]

    def q(z):
        return c + z * (s + a * z)

    def curvature(z):
        _, _, half, sixth = spec.coefficients(q(z))
        speed = s + 2 * a * z
        if not speed and not half:
            # At a vertex on a simple inflection, divide out (z-zv)²
            # in the endpoint sign. Otherwise the knot zero can mask a
            # second root strictly inside this same curvature interval.
            return 10 * a**2 * sixth
        return speed**2 * sixth + 2 * a * half

    def derivative(z):
        _, slope, half, _ = spec.coefficients(q(z))
        return 2 * z * (s + 2 * a * z) ** 2 * half + s * (p - slope)

    def numerator(z):
        y = q(z)
        return z * ((s + 2 * a * z) * spec.coefficients(y)[1] + s * p) - 2 * spec.difference(c, y)

    lo, hi = sorted((q(left), q(right)))
    knots = {left, right}
    for y in turning_points(spec, 1, lo, hi, exhaustive=True):
        knots.update(z for z in _quadratic_preimages(s, a, y - c) if left < z < right)
    knots.update(_monotone_roots(curvature, sorted(knots)))
    knots.update(_monotone_roots(derivative, sorted(knots)))
    return _monotone_roots(numerator, sorted(knots))


def quadratic_composition_reference(spec: PrimitiveReference, center, slope, top, box, clip=None):
    """Local sharp quotient hull for smooth activations on stored 1D inputs.

    Work at the caller's mpmath precision. Keep clipping contacts even if both
    neighboring slices are empty. Only nonempty open arcs supply center limits.
    """
    c, s = mp.mpf(center), mp.mpf(slope)
    al, au = map(mp.mpf, top)
    l, r = map(mp.mpf, box)
    yl, yu = map(mp.mpf, clip) if clip is not None else (-mp.inf, mp.inf)
    if not (al <= au and l <= 0 <= r and yl <= c <= yu):
        raise ValueError("Invalid quadratic composition domain")
    _, p, half, _ = spec.coefficients(c)
    values = []
    levels = {y for y in (yl, yu) if mp.isfinite(y)}

    def q(z, a):
        return c + z * (s + a * z)

    def quotient(z, y):
        return (spec.difference(c, y) - p * s * z) / z**2

    if not spec.increasing:
        args = [q(z, a) for z in (l, r, 0) for a in (al, au)]
        for a in (al, au):
            if a and l < -s / (2 * a) < r:
                args.append(c - s**2 / (4 * a))
        levels.update(
            turning_points(spec, 0, max(yl, min(args)), min(yu, max(args)), exhaustive=True)
        )

    for a in {al, au}:
        cuts = {l, mp.mpf(0), r}
        if a:
            cuts.update(z for z in (-s / (2 * a), -s / a) if l < z < r)
        for z in cuts:
            if z and yl <= q(z, a) <= yu:
                values.append(quotient(z, q(z, a)))
        for y in levels:
            for z in _quadratic_preimages(s, a, y - c):
                if z and l <= z <= r:
                    values.append(quotient(z, y))
                    cuts.add(z)
        for left, right in pairwise(sorted(cuts)):
            if yl <= q((left + right) / 2, a) <= yu:
                if not left or not right:
                    values.append(a * p + s**2 * half)
                if s or a:
                    for z in _moving_contacts(spec, c, s, a, left, right):
                        if z and left < z < right:
                            values.append(quotient(z, q(z, a)))

    # At a fixed argument, extrema occur at box ends, intersections with
    # either endpoint parabola, or the single critical offset 2*df/(p*s).
    for y in levels:
        offsets = [l, r]
        if p * s:
            offsets.append(2 * spec.difference(c, y) / (p * s))
        for z in offsets:
            if z and l <= z <= r and q(z, al) <= y <= q(z, au):
                values.append(quotient(z, y))
    if not values:
        raise ValueError("No feasible nonzero offset")
    return min(values), max(values)

"""Pow scalar device functions; numerics mirror ``jax_enclosures.primitives.pow.enclosures``.

Exponent classes, series tables, domains and padding come from
``primitive_constants.pow``, so both backends share one numerical source. Real
branches replace the JAX selects. Fixed coefficients repeat the native JAX JVP
chain of the bound primitive as XLA's GPU code generator emits it after
algebraic simplification (``common.native_jax``):

* sqrt: (s, 0.5*rsqrt(c), ((-(0.5/s)*0.5)*(1/(s*s)))*0.5) with s = sqrt(c);
* rsqrt: q = (r/c)*-0.5 with r = rsqrt(c), (r, q, (q/c + (r*-1)*(1/(c*c)))*-0.25);
* cbrt: f1 = (1/(u*u))*fl(1/3), (u, f1, (f1*((1/(u*(u*u)))*-2))*fl(fl(1/3)/2));
* reciprocal: (1/c, -1/(c*c), 1/(c*(c*c))) via native divisions/products;
* pow: (P(c, p), P(c, p1)*p, P(c, p2)*fl(p*p1)/2) with p1 = fl(p - 1), p2 = fl(p1 - 1)
  and P(x, e) = 1, x, x*x, x*(x*x) or 1/x for e = 0, 1, 2, 3, -1, else pow(x, e);
* ipow: integer exponentiation by squaring and JAX's integer-power JVP chain.

Each (exponent, native) pair is its own specialization: the plan's formula
class (KIND), domain rule and tables are compile-time names. See
``common.primitive`` for ``Real``, ``Interval`` and the bound names.
"""

from functools import cache, partial

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import pow as source
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    integer_power_function,
    reciprocal_interval_function,
)
from jnp_bounds.warp_kernels.common.native_jax import native_jax, native_roots
from jnp_bounds.warp_kernels.common.primitive import (
    EPS,
    GUARD,
    D,
    Interval,
    Real,
    WarpPrimitive,
    bound_in_setup,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype, stored_neighbors
from jnp_bounds.warp_kernels.common.scalar_math import endpoint_rule, horner_function
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals

KIND = bound_in_setup("KIND")  # remainder formula class
NATIVE = bound_in_setup("NATIVE")  # the bound JAX primitive
DOMAIN = bound_in_setup("DOMAIN")  # see primitive_constants.pow.PowPlan.domain
PLAN = bound_in_setup("PLAN")  # primitive_constants.pow.PowPlan
INCREASING = bound_in_setup("INCREASING")  # f^(D) increasing for x > 0
FLIPS = bound_in_setup("FLIPS")  # the endpoint order reverses on x < 0
LOWER_WEIGHTS = bound_in_setup("LOWER_WEIGHTS")  # (2 + 2D + i)*|binom(p, i)|, i < D
THIRD = bound_in_setup("THIRD")  # fl(1/3) and fl(fl(1/3)/2) for cbrt
POWER_SCALES = bound_in_setup("POWER_SCALES")  # fl(p), second multiplier for pow/ipow
binomial_series = bound_in_setup("binomial_series")  # B_{p,D}(t) near the center
binomial_weights = bound_in_setup("binomial_weights")  # its rounding weights in |t|
expm1 = bound_in_setup("expm1")
native_sqrt = bound_in_setup("native_sqrt")
native_rsqrt = bound_in_setup("native_rsqrt")
native_cbrt = bound_in_setup("native_cbrt")
native_pow = bound_in_setup("native_pow")
native_power0 = bound_in_setup("native_power0")  # P(x, p)
native_power1 = bound_in_setup("native_power1")  # P(x, p - 1)
native_power2 = bound_in_setup("native_power2")  # P(x, p - 2)
native_mul = bound_in_setup("native_mul")
native_add = bound_in_setup("native_add")
native_div = bound_in_setup("native_div")
derivative_image = bound_in_setup("derivative_image")


def padded(value: Real, pad: Real) -> Interval:
    """[value - pad, value + pad], or [-inf, inf] where either is not finite."""
    if wp.isfinite(value) and wp.isfinite(pad):
        return Interval(value - pad, value + pad)
    return Interval(Real(-wp.inf), Real(wp.inf))


def root_quotient(c: Real, x: Real) -> Real:
    """Cancellation-free quotients for 1/x, the real cube root, sqrt and rsqrt."""
    if wp.static(KIND == "reciprocal"):
        b = Real(1) / c
        a = Real(1) / x
        if wp.static(D == 1):
            return -a * b
        if wp.static(D == 2):
            return b * b * a
        return -(b * b) * b * a
    elif wp.static(KIND == "cbrt"):
        u = native_cbrt(x)
        v = native_cbrt(c)
        r = Real(1) / (u * (u + v) + v * v)
        b = Real(1) / v
        if wp.static(D == 1):
            return r
        if wp.static(D == 2):
            return -((u + Real(2) * v) * r) * (r * b * b) / Real(3)
        numerator = ((u + Real(3) * v) * u + Real(6) * (v * v)) * u + Real(5) * (v * v) * v
        return (numerator * r) * (r * b) * (r * b) * (b * b * b) / Real(9)
    elif wp.static(KIND == "sqrt"):
        u = native_sqrt(x)
        v = native_sqrt(c)
        r = Real(1) / (u + v)
        b = Real(1) / v
        if wp.static(D == 1):
            return r
        if wp.static(D == 2):
            return -(r * (r * b)) / Real(2)
        return ((u + Real(3) * v) * r) * (r * b) * (r * b) * b / Real(8)
    else:  # rsqrt
        u = native_sqrt(x)
        v = native_sqrt(c)
        r = Real(1) / (u + v)
        b = Real(1) / v
        g = (Real(1) / u * b) * r
        if wp.static(D == 1):
            return -g
        if wp.static(D == 2):
            return ((u + Real(2) * v) * r) * g * (b * b) / Real(2)
        numerator = (Real(3) * u + Real(9) * v) * u + Real(8) * (v * v)
        return -(numerator * r * r) * g * ((b * b) * (b * b)) / Real(8)


def polynomial_ratio(c: Real, x: Real) -> Interval:
    """sum_j binom(n, D + j) c**(n-D-j) z**j for an integer n > D, in z = x - c."""
    if c == Real(0) and x == Real(0):
        return Interval(Real(0), Real(0))  # n > D: every monomial vanishes.
    z = x - c
    center_power = Real(1)
    value = Real(wp.static(PLAN.series[-1]))
    scale = wp.abs(value)
    for i in range(wp.static(len(PLAN.series) - 1)):
        center_power = center_power * c
        coefficient = Real(wp.static(PLAN.series[len(PLAN.series) - 2 - i])) * center_power
        value = value * z + coefficient
        scale = scale * wp.abs(z) + wp.abs(coefficient)
    # Each term carries at most len(series) roundings: c**k, Horner steps and z.
    pad = Real(wp.static(source._K_SERIES * len(PLAN.series) * EPS)) * scale
    return padded(value, pad + Real(wp.static(GUARD)))


def general_ratio(c: Real, x: Real) -> Interval:
    """Binomial series near the center, expm1(p*log(x/c)) away from it."""
    t = (x - c) / c
    factor = Real(0)
    pad = Real(0)
    if wp.abs(t) <= Real(wp.static(PLAN.t_series)):
        factor = binomial_series(t)
        weight = binomial_weights(wp.abs(t))
        pad = Real(wp.static(source._K_SERIES * EPS)) * weight + Real(wp.static(PLAN.tail))
    else:
        log_ratio = wp.log(x / c)
        expm1_value = expm1(Real(wp.static(PLAN.exponent)) * log_ratio)
        factor = expm1_value
        magnitude = Real(wp.static(1 + 2 * D)) * wp.abs(expm1_value)
        term = Real(1)
        for i in range(wp.static(D - 1)):
            term = term * t
            factor = factor - Real(wp.static(PLAN.lower[i])) * term
            magnitude = magnitude + Real(wp.static(LOWER_WEIGHTS[i])) * wp.abs(term)
        magnitude = magnitude + (expm1_value + Real(1)) * Real(wp.static(abs(PLAN.exponent))) * (
            Real(1) + Real(2) * wp.abs(log_ratio)
        )
        pad = Real(wp.static(source._K_AWAY * EPS)) * magnitude
        for _ in range(wp.static(D)):
            factor = factor / t
            pad = pad / wp.abs(t)
    scale = native_pow(c, Real(wp.static(PLAN.exponent - D)))
    value = scale * factor
    pad = (
        wp.abs(scale) * pad
        + Real(wp.static(source._K_SCALE * EPS)) * wp.abs(value)
        + Real(wp.static(GUARD))
    )
    return padded(value, pad)


def ratio(c: Real, x: Real) -> Interval:
    """Outward bound for the degree-D remainder ratio, [-inf, inf] where not finite."""
    if wp.static(KIND == "constant"):
        return Interval(Real(wp.static(PLAN.top)), Real(wp.static(PLAN.top)))
    elif wp.static(KIND == "polynomial"):
        return polynomial_ratio(c, x)
    elif wp.static(KIND == "general"):
        return general_ratio(c, x)
    elif wp.static(KIND == "derivative"):
        return derivative_image(Interval(wp.min(c, x), wp.max(c, x)))
    else:
        value = root_quotient(c, x)
        pad = Real(wp.static(source._K_ROOT * EPS)) * wp.abs(value) + Real(wp.static(GUARD))
        return padded(value, pad)


def valid(c: Real, lo: Real, hi: Real) -> bool:
    """The plan's domain contract; the region contains c."""
    if not (wp.isfinite(c) and wp.isfinite(lo) and wp.isfinite(hi)):
        return False
    if wp.static(DOMAIN == "all"):
        return True
    if wp.static(DOMAIN == "nonnegative_or_nonpositive"):
        return wp.static(NATIVE == "ipow") or lo >= Real(0) or hi <= Real(0)
    if wp.static(DOMAIN == "sign_consistent"):
        return lo > Real(0) or hi < Real(0)
    if wp.static(DOMAIN == "sqrt"):
        return lo >= Real(0) and c > Real(0)
    return lo > Real(0)


def top(c: Real, lo: Real, hi: Real) -> Interval:
    """Theorem 1 endpoints in the order of f^(D+1)'s sign; NaN for invalid lanes."""
    if not valid(c, lo, hi):
        return Interval(Real(wp.nan), Real(wp.nan))
    if wp.static(KIND == "derivative"):
        return derivative_image(Interval(lo, hi))
    at_lo = ratio(c, lo)
    at_hi = ratio(c, hi)
    if wp.static(NATIVE == "ipow" and DOMAIN == "nonnegative_or_nonpositive"):  # noqa: SIM102
        # A nonnegative convex quotient has its maximum at one endpoint.
        if lo < Real(0) and hi > Real(0):
            return Interval(Real(0), wp.max(at_lo[1], at_hi[1]))
    is_increasing = wp.static(INCREASING)
    # x**(p - D - 1) has an odd power on x < 0: the order reverses there.
    if wp.static(FLIPS) and hi <= Real(0) and lo < Real(0):
        is_increasing = not is_increasing
    return endpoint_rule(at_lo, at_hi, is_increasing)


def native(c: Real):
    """(p0, p1, p2): native JAX f, its JVP and half its second JVP (module docstring)."""
    if wp.static(NATIVE == "sqrt"):
        s = native_sqrt(c)
        half = Real(0.5)
        p2 = native_mul(
            native_mul(
                native_mul(-native_div(half, s), half), native_div(Real(1), native_mul(s, s))
            ),
            half,
        )
        return s, native_mul(half, native_rsqrt(c)), p2
    elif wp.static(NATIVE == "rsqrt"):
        r = native_rsqrt(c)
        q = native_mul(native_div(r, c), Real(-0.5))
        p2 = native_mul(
            native_add(
                native_div(q, c),
                native_mul(native_mul(r, Real(-1)), native_div(Real(1), native_mul(c, c))),
            ),
            Real(-0.25),
        )
        return r, q, p2
    elif wp.static(NATIVE == "cbrt"):
        u = native_cbrt(c)
        uu = native_mul(u, u)
        p1 = native_mul(native_div(Real(1), uu), Real(wp.static(THIRD[0])))
        p2 = native_mul(
            native_mul(p1, native_mul(native_div(Real(1), native_mul(u, uu)), Real(-2))),
            Real(wp.static(THIRD[1])),
        )
        return u, p1, p2
    elif wp.static(NATIVE == "reciprocal"):
        # integer_pow(c,-1): its JVP uses integer powers -2 and -3.
        square = native_mul(c, c)
        return (
            native_div(Real(1), c),
            -native_div(Real(1), square),
            native_div(Real(1), native_mul(c, square)),
        )
    elif wp.static(NATIVE == "ipow"):
        value = native_power0(c)
        if wp.static(PLAN.exponent == 0):
            return value, Real(0), Real(0)
        if wp.static(PLAN.exponent == 1):
            return value, Real(1), Real(0)
        first = native_mul(Real(wp.static(POWER_SCALES[0])), native_power1(c))
        if wp.static(PLAN.exponent == 2):
            return value, first, Real(1)
        second = native_mul(Real(wp.static(POWER_SCALES[1])), native_power2(c))
        return (
            value,
            first,
            native_mul(native_mul(Real(wp.static(POWER_SCALES[0])), second), Real(0.5)),
        )
    else:
        return (
            native_power0(c),
            native_mul(native_power1(c), Real(wp.static(POWER_SCALES[0]))),
            native_mul(native_power2(c), Real(wp.static(POWER_SCALES[1]))),
        )


def _native_power(dtype: type, e: float) -> wp.Function:
    """P(x, e): XLA's simplified lax.pow with a literal exponent."""
    mul, _, div, _ = native_jax(dtype)
    _, _, _, power = native_roots(dtype)

    @wp.func
    def native_power(x: dtype) -> dtype:
        if wp.static(e == 0):
            return dtype(1)
        if wp.static(e == 1):
            return x
        if wp.static(e == 2):
            return mul(x, x)
        if wp.static(e == 3):
            return mul(x, mul(x, x))
        if wp.static(e == -1):
            return div(dtype(1), x)
        return power(x, dtype(wp.static(e)))

    return native_power


@cache
def _native_integer_power(dtype, exponent):
    """The multiply order of JAX's native integer_pow lowering."""
    mul, _, div, _ = native_jax(dtype)
    bits = tuple(int(bit) for bit in reversed(f"{abs(exponent):b}"))
    first = bits.index(1) if exponent else 0
    remaining = bits[first + 1 :]

    @wp.func(module="unique")
    def power(x: dtype) -> dtype:
        if wp.static(exponent == 0):
            return dtype(1)
        base = x
        for _i in range(wp.static(first)):
            base = mul(base, base)
        result = base
        for i in range(wp.static(len(remaining))):
            base = mul(base, base)
            if wp.static(remaining[i] != 0):
                result = mul(result, base)
        if wp.static(exponent < 0):
            return div(dtype(1), result)
        return result

    return power


@cache
def integer_image(dtype, *, exponent):
    exponent = source.validate(exponent, "ipow", numpy_dtype(dtype))
    power = integer_power_function(dtype, abs(exponent))
    if exponent >= 0:
        return power
    from ...common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    reciprocal = reciprocal_interval_function(dtype)

    @wp.func(module="unique")
    def image(region: interval) -> interval:
        return reciprocal(power(region))

    return image


def _derivative_image(dtype, plan):
    from ...common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    low, high = stored_neighbors(plan.top, dtype)
    power = integer_image(dtype, exponent=plan.exponent - plan.degree)
    mul = corrected_interval_arithmetic(dtype)[3]

    @wp.func(module="unique")
    def image(region: interval) -> interval:
        bounds = mul(power(region), interval(dtype(low), dtype(high)))
        if wp.isnan(bounds[0]) or wp.isnan(bounds[1]):
            return interval(dtype(-wp.inf), dtype(wp.inf))
        return bounds

    return image


def setup(dtype, degree, *, exponent, native):
    plan = source.plan(exponent, native, degree, numpy_dtype(dtype))
    numpy = numpy_dtype(dtype).type
    native_mul, native_add, native_div, _ = native_jax(dtype)
    native_sqrt, native_rsqrt, native_cbrt, native_pow = native_roots(dtype)
    third = float(numpy(1 / 3))
    p = numpy(plan.exponent)
    p1 = p - numpy(1)
    p2 = p1 - numpy(1)
    power = (
        tuple(_native_integer_power(dtype, plan.exponent - i) for i in range(3))
        if native == "ipow"
        else tuple(_native_power(dtype, float(q)) for q in (p, p1, p2))
    )
    return {
        "KIND": plan.kind,
        "NATIVE": plan.native,
        "DOMAIN": plan.domain,
        "PLAN": plan,
        "INCREASING": plan.increasing,
        "FLIPS": plan.negative_increasing is not None
        and plan.negative_increasing != plan.increasing,
        "LOWER_WEIGHTS": tuple(
            (2 + 2 * degree + i) * abs(coefficient) for i, coefficient in enumerate(plan.lower)
        ),
        "THIRD": (third, float(numpy(third) * numpy(0.5))),
        "POWER_SCALES": (
            float(p),
            float(numpy(exponent - 1)) if native == "ipow" else float((p * p1) * numpy(0.5)),
        ),
        # General powers only; other classes have no series (a constant stand-in).
        "binomial_series": horner_function(dtype, plan.series or (0.0,)),
        "binomial_weights": horner_function(dtype, plan.weights or (0.0,)),
        "expm1": transcendentals(dtype)[1],
        "native_sqrt": native_sqrt,
        "native_rsqrt": native_rsqrt,
        "native_cbrt": native_cbrt,
        "native_pow": native_pow,
        "native_power0": power[0],
        "native_power1": power[1],
        "native_power2": power[2],
        "derivative_image": _derivative_image(dtype, plan) if plan.kind == "derivative" else None,
        "native_mul": native_mul,
        "native_add": native_add,
        "native_div": native_div,
    }


def _primitive(name, params, setup):
    return WarpPrimitive(
        name,
        (1, 2, 3),
        ratio=ratio,
        native=native,
        top=top,
        helpers=(padded, root_quotient, polynomial_ratio, general_ratio, valid),
        params=params,
        setup=setup,
    )


POW = _primitive("pow", ("exponent", "native"), setup)
INTEGER_POW = _primitive("ipow", ("exponent",), partial(setup, native="ipow"))


def value_range(dtype, *, exponent, native):
    if exponent < 0 and exponent != -1:
        return None
    return power_image(dtype, exponent=exponent, native=native)


@cache
def outward_image_function(dtype):
    """Pad native endpoint values [low, high] of a power image outward."""
    from ...common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    info = np.finfo(numpy_dtype(dtype))
    tolerance, tiny = float(8 * info.eps), float(info.tiny)
    largest = float(info.max)

    @wp.func
    def outward(low: dtype, high: dtype) -> interval:
        low = wp.where(
            low == dtype(wp.inf),
            dtype(largest),
            low - (dtype(tolerance) * wp.abs(low) + dtype(tiny)),
        )
        high = wp.where(
            high == -dtype(wp.inf),
            -dtype(largest),
            high + (dtype(tolerance) * wp.abs(high) + dtype(tiny)),
        )
        return interval(low, high)

    return outward


@cache
def power_side_function(dtype, bounds, upper):
    """One corner gives the endpoint of x**e for positive x and e in bounds."""
    from ...common.types import dtype_to_vec2_map

    lo, hi = bounds
    if lo < 0 < hi:
        raise ValueError("Exponent bounds must not straddle zero")
    interval = dtype_to_vec2_map[dtype]
    endpoint = int(upper)
    argument = int((lo >= 0) == upper)
    if lo == hi:
        fixed = power_image(dtype, exponent=lo, native="pow")

        @wp.func(module="unique")
        def fixed_side(x: interval) -> dtype:
            t = x[wp.static(argument)]
            return fixed(interval(t, t))[wp.static(endpoint)]

        return fixed_side

    power = native_roots(dtype)[3]
    outward = outward_image_function(dtype)

    @wp.func(module="unique")
    def side(x: interval) -> dtype:
        t = x[wp.static(argument)]
        e = dtype(lo)
        if (t >= dtype(1)) == wp.static(upper):
            e = dtype(hi)
        v = power(t, e)
        bounds = outward(v, v)
        if wp.static(upper):
            return bounds[1]
        return wp.max(dtype(0), bounds[0])

    return side


@cache
def power_image(dtype, *, exponent, native):
    from ...common.types import dtype_to_vec2_map

    if exponent == -1:
        return reciprocal_interval_function(dtype)
    interval = dtype_to_vec2_map[dtype]
    if exponent in (0, 1, 2):
        evaluate = integer_power_function(dtype, int(exponent))
    else:
        evaluate = _power_image_general(dtype, exponent, native)

    @wp.func(module="unique")
    def image(region: interval) -> interval:
        if wp.isnan(region) or region[0] > region[1]:
            return interval(dtype(wp.nan), dtype(wp.nan))
        return evaluate(region)

    return image


def _power_image_general(dtype, exponent, native):
    from ...common.types import dtype_to_vec2_map

    interval = dtype_to_vec2_map[dtype]
    sqrt, rsqrt, cbrt, _ = native_roots(dtype)
    fun = {"sqrt": sqrt, "rsqrt": rsqrt, "cbrt": cbrt}.get(native)
    if fun is None:
        fun = _native_power(dtype, exponent)
    outward = outward_image_function(dtype)
    integer = float(exponent).is_integer()

    @wp.func(module="unique")
    def image(region: interval) -> interval:
        lo, hi = region[0], region[1]
        if wp.static(not integer and native != "cbrt"):  # noqa: SIM102 - prune unsupported branch
            if lo < dtype(0):
                return interval(dtype(wp.nan), dtype(wp.nan))
        if wp.static(exponent < 0):  # noqa: SIM102 - prune unsupported branch
            if lo <= dtype(0) and hi >= dtype(0):
                return interval(-dtype(wp.inf), dtype(wp.inf))
        x, y = fun(lo), fun(hi)
        padded = outward(wp.min(x, y), wp.max(x, y))
        low, high = padded[0], padded[1]
        if wp.static(integer and exponent > 0 and exponent % 2 == 0):  # noqa: SIM102 - prune unsupported branch
            if lo <= dtype(0) and hi >= dtype(0):
                low = dtype(0)
        if wp.static(not integer and native != "cbrt"):
            low = wp.max(low, dtype(0))
        return interval(low, high)

    return image

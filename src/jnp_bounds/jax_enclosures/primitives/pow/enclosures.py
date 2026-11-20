"""Scalar pow enclosures with fixed coefficients below the final degree.

For f(x) = x**p, center c and t = (x - c)/c, the degree-d remainder ratio is

    R(c, x) = (f(x) - T_{d-1}(x)) / (x - c)**d = c**(p - d) * B_{p,d}(t),
    B_{p,d}(t) = ((1 + t)**p - sum_{i<d} binom(p, i) t**i) / t**d,

with B_{p,d}(0) = binom(p, d). The sign of f^(d+1) orders the endpoint ratios
by Theorem 1 of Streeter & Dillon; ``primitive_constants.pow`` selects the
formula and domain. Integer powers use an exact constant or a finite polynomial;
roots use cancellation-free identities. General powers use a binomial series
near the center and expm1(p*log(x/c)) away from it.
Constant top coefficients receive no padding; rounded fixed coefficients can
still cause containment misses.

Padding scales with contributing term magnitudes. Nonfinite ratios widen to
[-inf, inf]; invalid domain lanes return NaN top coefficients. The rounding
budgets are checked against high-precision references, not formally proved.
"""

import functools

import jax.numpy as jnp
import numpy as np
from jax import lax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.primitive_constants import pow as source
from jnp_bounds.types import ElementwiseTaylorEnclosure, Interval, IntervalRep, jax_NDArray


def _padded(value: jax_NDArray, pad: jax_NDArray) -> Interval:
    """[value - pad, value + pad], or [-inf, inf] where either is not finite."""
    bad = ~(jnp.isfinite(value) & jnp.isfinite(pad))
    infinity = jnp.full_like(value, jnp.inf)
    return Interval(jnp.where(bad, -infinity, value - pad), jnp.where(bad, infinity, value + pad))


def _root_ratio(plan: source.PowPlan, c: jax_NDArray, x: jax_NDArray) -> jax_NDArray:
    """Cancellation-free quotients for sqrt, rsqrt, the real cube root and 1/x."""
    d = plan.degree
    if plan.kind == "reciprocal":  # (-1)**d / (c**d x)
        b, a = 1 / c, 1 / x
        return (-a * b, b * b * a, -(b * b) * b * a)[d - 1]
    if plan.kind == "cbrt":  # u**3 = x, v**3 = c, S = u**2 + u v + v**2 = (x - c)/(u - v)
        u, v = jnp.cbrt(x), jnp.cbrt(c)
        r, b = 1 / (u * (u + v) + v * v), 1 / v
        if d == 1:
            return r
        if d == 2:  # -(u + 2v)/(3 v**2 S**2)
            return -((u + 2 * v) * r) * (r * b * b) / 3
        # (u**3 + 3u**2 v + 6u v**2 + 5v**3)/(9 v**5 S**3); same signs, no cancellation.
        numerator = ((u + 3 * v) * u + 6 * (v * v)) * u + 5 * (v * v) * v
        return (numerator * r) * (r * b) * (r * b) * (b * b * b) / 9
    u, v = jnp.sqrt(x), jnp.sqrt(c)
    r, b = 1 / (u + v), 1 / v
    if plan.kind == "sqrt":
        if d == 1:
            return r
        if d == 2:  # -1/(2 v (u + v)**2)
            return -(r * (r * b)) / 2
        return ((u + 3 * v) * r) * (r * b) * (r * b) * b / 8  # (u + 3v)/(8 v**3 (u + v)**3)
    g = (1 / u * b) * r  # rsqrt: 1/(u v (u + v)), u = sqrt(x) > 0
    if d == 1:
        return -g
    if d == 2:  # (u + 2v)/(2 u v**3 (u + v)**2)
        return ((u + 2 * v) * r) * g * (b * b) / 2
    # -(3u**2 + 9uv + 8v**2)/(8 u v**5 (u + v)**3)
    return -(((3 * u + 9 * v) * u + 8 * (v * v)) * r * r) * g * ((b * b) * (b * b)) / 8


def _polynomial_ratio(plan: source.PowPlan, c: jax_NDArray, x: jax_NDArray) -> Interval:
    """sum_j binom(n, d + j) c**(n - d - j) z**j for an integer n > d, in z = x - c."""
    z, count = x - c, len(plan.series)
    # From the highest power of z down; the power of c grows by one per step.
    center_power = jnp.ones_like(c)
    value = jnp.full_like(c, plan.series[-1])
    scale = jnp.abs(value)
    for j in reversed(range(count - 1)):
        center_power = center_power * c
        coefficient = plan.series[j] * center_power
        value, scale = value * z + coefficient, scale * jnp.abs(z) + jnp.abs(coefficient)
    # Each term carries at most count roundings: c**k, Horner steps and z.
    info = jnp.finfo(c.dtype)
    pad = source._K_SERIES * count * info.eps * scale + 8 * info.tiny
    # n > degree: every monomial vanishes at (0, 0).
    return _padded(value, jnp.where((c == 0) & (x == 0), 0, pad))


def _general_ratio(plan: source.PowPlan, c: jax_NDArray, x: jax_NDArray) -> Interval:
    d, p = plan.degree, plan.exponent
    info = jnp.finfo(c.dtype)
    t = (x - c) / c
    use_series = jnp.abs(t) <= plan.t_series

    # Both arms of a select may execute. Keep each arm on benign arguments.
    series_t = jnp.where(use_series, t, jnp.zeros_like(t))
    series = _horner(plan.series, series_t)
    # (1 + j)|b_j||t|**j bounds Horner rounding and the rounding of t.
    series_pad = source._K_SERIES * info.eps * _horner(plan.weights, jnp.abs(series_t)) + plan.tail

    away_t = jnp.where(use_series, jnp.ones_like(t), t)
    log_ratio = jnp.log(jnp.where(use_series, 2 * jnp.ones_like(t), x / c))
    expm1_value = jnp.expm1(p * log_ratio)
    away_ratio, magnitude = expm1_value, jnp.abs(expm1_value)
    term = jnp.ones_like(t)
    for i, coefficient in enumerate(plan.lower, start=1):
        term = term * away_t
        away_ratio = away_ratio - coefficient * term
        magnitude = magnitude + (1 + 2 * d + i) * abs(coefficient) * jnp.abs(term)
    # One eps per operation: expm1(p*log(u)) inherits |p|*(1 + 2|log u|) of argument
    # error, scaled by u**p; the sum, the rounding of t (at most i per term t**i)
    # and the d divisions by t add (1 + 2d) of every term.
    magnitude = (
        magnitude
        + 2 * d * jnp.abs(expm1_value)
        + (expm1_value + 1) * abs(p) * (1 + 2 * jnp.abs(log_ratio))
    )
    away_pad = source._K_AWAY * info.eps * magnitude
    for _ in range(d):
        away_ratio, away_pad = away_ratio / away_t, away_pad / jnp.abs(away_t)

    factor = jnp.where(use_series, series, away_ratio)
    factor_pad = jnp.where(use_series, series_pad, away_pad)
    scale = jnp.power(c, jnp.asarray(p - d, c.dtype))
    value = scale * factor
    pad = jnp.abs(scale) * factor_pad + source._K_SCALE * info.eps * jnp.abs(value)
    return _padded(value, pad + 8 * info.tiny)


def _ratio_bounds(x0: jax_NDArray, x: jax_NDArray, degree: int, *, exponent, native) -> Interval:
    """Outward bound on R(x0, x); [-inf, inf] where it is not finite."""
    plan = source.plan(exponent, native, degree, np.dtype(x0.dtype))
    if plan.kind == "constant":
        value = jnp.full_like(x, plan.top)
        return Interval(value, value)
    if plan.kind == "polynomial":
        return _polynomial_ratio(plan, x0, x)
    if plan.kind == "general":
        return _general_ratio(plan, x0, x)
    if plan.kind == "derivative":
        return _derivative_image(plan, jnp.minimum(x0, x), jnp.maximum(x0, x))
    value = _root_ratio(plan, x0, x)
    info = jnp.finfo(x0.dtype)
    return _padded(value, source._K_ROOT * info.eps * jnp.abs(value) + 8 * info.tiny)


def pow_linear_ratio_bounds(x0, x, *, exponent, native) -> Interval:
    """Return an outward bound for the degree-1 pow remainder ratio."""
    return _ratio_bounds(x0, x, 1, exponent=exponent, native=native)


def pow_ratio_bounds(x0, x, *, exponent, native) -> Interval:
    """Return an outward bound for the degree-2 pow remainder ratio."""
    return _ratio_bounds(x0, x, 2, exponent=exponent, native=native)


def pow_cubic_ratio_bounds(x0, x, *, exponent, native) -> Interval:
    """Return an outward bound for the degree-3 pow remainder ratio."""
    return _ratio_bounds(x0, x, 3, exponent=exponent, native=native)


def valid_region(
    plan: source.PowPlan, center: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> jax_NDArray:
    """The plan's domain contract, per lane; the region contains the center."""
    finite = jnp.isfinite(center) & jnp.isfinite(lower) & jnp.isfinite(upper)
    match plan.domain:
        case "all":
            return finite
        case "nonnegative_or_nonpositive":
            return finite if plan.native == "ipow" else finite & ((lower >= 0) | (upper <= 0))
        case "sign_consistent":
            return finite & ((lower > 0) | (upper < 0))
        case "sqrt":
            return finite & (lower >= 0) & (center > 0)
        case _:
            return finite & (lower > 0)


def pow_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray, degree: int, *, exponent, native
) -> Interval:
    """Theorem 1 endpoint rule in the order of f^(d+1)'s sign; NaN for invalid lanes."""
    plan = source.plan(exponent, native, degree, np.dtype(x0.dtype))
    if plan.kind == "derivative":
        low, high = ia.endpoints(_derivative_image(plan, lower, upper))
    else:
        at_lower = _ratio_bounds(x0, lower, degree, exponent=exponent, native=native)
        at_upper = _ratio_bounds(x0, upper, degree, exponent=exponent, native=native)
        increasing = jnp.full(jnp.broadcast_shapes(x0.shape, lower.shape), plan.increasing)
        if plan.negative_increasing is not None and plan.negative_increasing != plan.increasing:
            # x**(p - d - 1) has an odd power on x < 0: the order reverses there.
            increasing = jnp.where((upper <= 0) & (lower < 0), not plan.increasing, plan.increasing)
        low = jnp.where(increasing, at_lower.lower, at_upper.lower)
        high = jnp.where(increasing, at_upper.upper, at_lower.upper)
        if native == "ipow" and plan.domain == "nonnegative_or_nonpositive":
            # Here n-d is even. The integral remainder ratio is a nonnegative
            # convex function of x, so its maximum is at one of the endpoints.
            crosses = (lower < 0) & (upper > 0)
            low = jnp.where(crosses, 0, low)
            high = jnp.where(crosses, jnp.maximum(at_lower.upper, at_upper.upper), high)
    valid = valid_region(plan, x0, lower, upper)
    nan = jnp.full_like(low, jnp.nan)
    return Interval(jnp.where(valid, low, nan), jnp.where(valid, high, nan))


def native_function(exponent: float | int, native: str):
    """The JAX function the fixed coefficients follow, as the graph binds it."""
    match native:
        case "sqrt":
            return lax.sqrt
        case "rsqrt":
            return lax.rsqrt
        case "cbrt":
            return lax.cbrt
        case "reciprocal":
            return lambda x: lax.integer_pow(x, -1)
        case "ipow":
            return lambda x: lax.integer_pow(x, exponent)
        case _:
            # A literal exponent of the input's dtype, as pow_p(x, p) in a jaxpr.
            return lambda x: lax.pow(x, np.asarray(exponent, x.dtype))


_validate = functools.partial(_scalar.validate, "pow")


def _enclosure(
    degree: int, center: jax_NDArray, region: IntervalRep, *, exponent, native
) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = pow_coefficient_bounds(center, lower, upper, degree, exponent=exponent, native=native)
    function = native_function(exponent, native)
    return _scalar.assemble(function, center, region, degree, bounds.lower, bounds.upper)


degree1 = functools.partial(_enclosure, 1)
degree2 = functools.partial(_enclosure, 2)
degree3 = functools.partial(_enclosure, 3)


def value_range(region, *, exponent, native):
    if exponent < 0 and exponent != -1:
        return None
    return power_image(region, exponent=exponent, native=native)


def power_image(region, *, exponent, native):
    """Monotone endpoint image, with the interior zero of even integer powers."""
    if exponent == -1:
        return ia.reciprocal(region)
    if float(exponent).is_integer() and exponent >= 0:
        return ia.power(region, int(exponent))
    lo, hi = ia.endpoints(region)
    fun = native_function(exponent, native)
    x, y = fun(lo), fun(hi)
    lower, upper = jnp.minimum(x, y), jnp.maximum(x, y)
    # libdevice approximation allowance on finite normal transcendental outputs.
    info = jnp.finfo(x.dtype)
    lower = jnp.where(
        jnp.isposinf(lower), info.max, lower - (8 * info.eps * jnp.abs(lower) + info.tiny)
    )
    upper = jnp.where(
        jnp.isneginf(upper), -info.max, upper + (8 * info.eps * jnp.abs(upper) + info.tiny)
    )
    if native != "cbrt" and not float(exponent).is_integer():
        lower = jnp.maximum(lower, 0)
        lower, upper = jnp.where(lo < 0, jnp.nan, lower), jnp.where(lo < 0, jnp.nan, upper)
    if exponent < 0:
        pole = (lo <= 0) & (hi >= 0)
        if not float(exponent).is_integer():
            pole &= lo >= 0
        lower, upper = jnp.where(pole, -jnp.inf, lower), jnp.where(pole, jnp.inf, upper)
    return Interval(lower, upper)


def integer_image(region, *, exponent):
    exponent = source.validate(exponent, "ipow", region.dtype)
    if exponent < 0:
        return ia.reciprocal(ia.power(Interval(*ia.endpoints(region)), -exponent))
    return ia.power(region, exponent)


def _derivative_image(plan, lower, upper):
    image = integer_image(Interval(lower, upper), exponent=plan.exponent - plan.degree)
    coefficient = jnp.asarray(plan.top, lower.dtype)
    # Enclose the once-rounded binomial coefficient as well as the products.
    bounds = ia.multiply(
        image, Interval(jnp.nextafter(coefficient, -jnp.inf), jnp.nextafter(coefficient, jnp.inf))
    )
    return Interval(
        jnp.where(jnp.isnan(bounds.lower), -jnp.inf, bounds.lower),
        jnp.where(jnp.isnan(bounds.upper), jnp.inf, bounds.upper),
    )

"""Scalar sin enclosures, and the periodic core shared with cos, degrees 1-3.

Every f in {sin, cos} is a derivative of sin: f = sin^(o) with o = 0 or 1, and
sin^(n)(x) = sin(x + n*pi/2). With s = f(x0), k = f'(x0) and t = x - x0,

    f(x0 + t) = s*cos(t) + k*sin(t),

so the remainder ratios depend on x0 only through s and k:

    R1 = (f(x) - s)/t           = s*t*C(t) + k*G(t),
    R2 = (f(x) - s - k*t)/t**2  = s*C(t) + k*S(t),
    R3 = (f(x) - s - k*t + s*t**2/2)/t**3 = s*t*U(t) + k*V(t),

    C = (cos t - 1)/t**2,  S = (sin t - t)/t**2,  G = sin(t)/t = 1 + t*S,

    U = (cos t - 1 + t**2/2)/t**4, V = S/t,

with C(0) = -1/2, S(0) = 0, U(0) = 1/24, V(0) = -1/6.
No phase c + t/2 is formed, so a large center never
enters an argument except through native sin/cos at the stored x0, which keep
their relative accuracy at any magnitude, including near multiples of pi/2.

* |t| <= _SINCOS_T_SERIES: C, V and U are fixed-length Horner chains in t**2.
* Beyond it, use native f(x) at the stored endpoint: R1 = (f(x) - s)/t,
  R2 = (R1 - k)/t, and R3 = (R2 + s/2)/t.
  R is O(1/t) there, so evaluating at the rounded t instead would
  amplify its rounding by |t| (as in exp.enclosures).
* Beyond it, at a computed offset t (the Theorem 2 point): C = -2*(sin(t/2)/t)**2
  has no cancellation at t near 2*pi*k, and S = (sin(t)/t - 1)/t loses at most
  a bounded factor since |sin(t)/t| < 0.85.

The top coefficient follows Streeter & Dillon on the stored region [a, b]:

* Degrees 1/3, Theorem 1: f' or f''' is monotone unless f vanishes inside. Native
  sin/cos keep the sign of the exact value at stored points, so for b - a < pi
  (at most one zero) equal endpoint signs certify monotonicity; then the
  endpoint ratios are the sharp interval.
* Degree 2, Theorem 2 by translation: after shifting by an extremum p of f''
  (a zero of f') and possibly negating, the Hessian is cos(t), even and
  decreasing on [0, pi]. If [a, b] lies inside [p - pi, p + pi], the hull of
  R2 at a, b and clip(2p - x0) is sharp. p is the extremum nearest the region
  midpoint, found from atan(k/s) without reducing x0.
* Otherwise Corollary 1: f^(d)/d! over [a, b], from its endpoint values and
  whichever of +/-1 it attains, located by angles within one period.

Padding scales with the summed magnitudes of the terms (as in tanh.enclosures).
The budgets are checked against high-precision references; they are not a
formal rounding-error proof.
"""

import functools
import math

import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives._composition import _hull
from jnp_bounds.jax_enclosures.primitives._numerics import _guard, _horner
from jnp_bounds.primitive_constants.sincos import (
    _K_ANGLE,
    _K_CUBIC,
    _K_RANGE,
    _K_SINCOS,
    _PI_LOWER,
    _SINCOS_T_SERIES,
    _series,
)
from jnp_bounds.types import ElementwiseTaylorEnclosure, Interval, IntervalRep, jax_NDArray


def _derivative(order: int, sine: jax_NDArray, cosine: jax_NDArray) -> jax_NDArray:
    """sin^(order) from native sin and cos at the same point; order is static."""
    return (sine, cosine, -sine, -cosine)[order % 4]


def _ratio(
    s: jax_NDArray, k: jax_NDArray, t: jax_NDArray, degree: int, fx: jax_NDArray | None = None
):
    """Degree-1/2/3 remainder ratio of s*cos(t) + k*sin(t) and its term scale.

    fx is native f at the stored endpoint x0 + t; without it, large offsets use
    the sinc forms at t itself.
    """
    small = jnp.abs(t) <= _SINCOS_T_SERIES
    # Both arms of a select may execute. Keep each arm on benign arguments.
    ts = jnp.where(small, t, jnp.zeros_like(t))
    c_table, s_table, u_table = _series(np.dtype(t.dtype))
    u = ts * ts
    tb = jnp.where(small, jnp.full_like(t, 2), t)
    if degree == 3:
        cubic_s = s * ts * _horner(u_table, u)
        cubic_k = k * _horner(s_table, u)
        series, series_scale = cubic_s + cubic_k, jnp.abs(cubic_s) + jnp.abs(cubic_k)
    else:
        c = _horner(c_table, u)
        sr = ts * _horner(s_table, u)
        if degree == 1:
            g = 1 + ts * sr
            series, series_scale = s * (ts * c) + k * g, jnp.abs(s * ts * c) + jnp.abs(k * g)
        else:
            series, series_scale = s * c + k * sr, jnp.abs(s * c) + jnp.abs(k * sr)
    if fx is not None:
        large = (fx - s) / tb
        large_scale = (jnp.abs(fx) + jnp.abs(s)) / jnp.abs(tb)
        if degree >= 2:
            large = (large - k) / tb
            large_scale = (large_scale + jnp.abs(k)) / jnp.abs(tb)
        if degree == 3:
            large = (large + s / 2) / tb
            large_scale = (large_scale + jnp.abs(s) / 2) / jnp.abs(tb)
    else:
        half = jnp.sin(tb / 2) / tb
        sinc = jnp.sin(tb) / tb
        cl = -2 * half * half
        if degree == 1:
            large, large_scale = s * (tb * cl) + k * sinc, jnp.abs(s * tb * cl) + jnp.abs(k * sinc)
        else:
            sl = (sinc - 1) / tb
            large, large_scale = s * cl + k * sl, jnp.abs(s * cl) + jnp.abs(k * sl)
            if degree == 3:
                large = (large + s / 2) / tb
                large_scale = (large_scale + jnp.abs(s) / 2) / jnp.abs(tb)
    return jnp.where(small, series, large), jnp.where(small, series_scale, large_scale)


def _padded(value: jax_NDArray, scale: jax_NDArray, degree: int) -> Interval:
    info = jnp.finfo(value.dtype)
    factor = _K_CUBIC if degree == 3 else _K_SINCOS
    pad = factor * info.eps * scale + _guard(value.dtype)
    return Interval(value - pad, value + pad)


def _derivative_range(order, degree, lower, upper, sa, ca, sb, cb) -> Interval:
    """Outward range of sin^(order + degree)/degree! on [lower, upper].

    sin^(n) peaks where x = pi/2 - n*pi/2 (mod 2*pi). An extremum is included
    when its angle, measured forward from that of `lower`, is within the width;
    angles near the boundary are included, which only widens the result.
    """
    eps = jnp.finfo(lower.dtype).eps
    n = order + degree
    fa, fb = _derivative(n, sa, ca), _derivative(n, sb, cb)
    # Native endpoint values lie within 1.4 ulp of exact; the attained extremes
    # +/-1 are exact. ulp(v) = eps * 2**(e-1) for v = m * 2**e, m in [1/2, 1).
    pa = _K_RANGE * jnp.ldexp(jnp.full_like(fa, eps), jnp.frexp(fa)[1] - 1)
    pb = _K_RANGE * jnp.ldexp(jnp.full_like(fb, eps), jnp.frexp(fb)[1] - 1)
    fa_lo, fa_hi, fb_lo, fb_hi = fa - pa, fa + pa, fb - pb, fb + pb
    width = upper - lower
    reach = width + _K_ANGLE * eps * (1 + width)
    start = jnp.arctan2(sa, ca)

    def attained(angle: float) -> jax_NDArray:
        ahead = angle - start
        return jnp.where(ahead < 0, ahead + 2 * math.pi, ahead) <= reach

    peak = math.pi / 2 - (n % 4) * math.pi / 2
    trough = peak + math.pi
    peak = math.remainder(peak, 2 * math.pi)
    trough = math.remainder(trough, 2 * math.pi)
    hi = jnp.where(attained(peak), jnp.ones_like(fa), jnp.maximum(fa_hi, fb_hi))
    lo = jnp.where(attained(trough), -jnp.ones_like(fa), jnp.minimum(fa_lo, fb_lo))
    if degree == 3:
        scale_lo, scale_hi = ia.rational_constant_bounds(1, 6, np.dtype(lower.dtype))
        scale = Interval(jnp.asarray(scale_lo, lower.dtype), jnp.asarray(scale_hi, lower.dtype))
        return ia.multiply(Interval(lo, hi), scale)
    # Division by 1 or 2 is exact.
    return Interval(lo / math.factorial(degree), hi / math.factorial(degree))


def _coefficient_bounds(
    order: int, x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray, degree: int
) -> Interval:
    """Top coefficient for f = sin^(order); assumes ordered finite endpoints containing x0."""
    s0, c0 = jnp.sin(x0), jnp.cos(x0)
    s, k = _derivative(order, s0, c0), _derivative(order + 1, s0, c0)
    sa, ca, sb, cb = jnp.sin(lower), jnp.cos(lower), jnp.sin(upper), jnp.cos(upper)
    ta, tb = lower - x0, upper - x0
    fa, fb = _derivative(order, sa, ca), _derivative(order, sb, cb)
    ends = [_padded(*_ratio(s, k, t, degree, fx), degree) for t, fx in ((ta, fa), (tb, fb))]
    fallback = _derivative_range(order, degree, lower, upper, sa, ca, sb, cb)
    bounds = _hull(*ends)
    if degree in (1, 3):
        # f'' = -f and f'''' = f: equal signs at stored endpoints, over a
        # width < pi, exclude a zero inside and certify monotonic f^(degree).
        ga, gb = _derivative(order + degree + 1, sa, ca), _derivative(order + degree + 1, sb, cb)
        sharp = (upper - lower < _PI_LOWER) & (jnp.sign(ga) * jnp.sign(gb) >= 0)
    else:
        # Zeros of f' near x0 are x0 + delta + j*pi with f'(x0 + delta) =
        # k*cos(delta) - s*sin(delta) = 0. Take the one nearest the midpoint.
        delta = jnp.arctan(k / s)
        j = jnp.round(((ta + tb) / 2 - delta) / math.pi)
        tp = delta + j * math.pi
        sharp = (ta >= tp - _PI_LOWER) & (tb <= tp + _PI_LOWER)
        reflected = jnp.clip(2 * tp, ta, tb)
        bounds = _hull(bounds, _padded(*_ratio(s, k, reflected, degree), degree))
    return Interval(
        jnp.where(sharp, bounds.lower, fallback.lower),
        jnp.where(sharp, bounds.upper, fallback.upper),
    )


def sincos_derivative_range(order, lower, upper):
    """Range of sin^(order+1), including every possible stationary point."""
    return _derivative_range(
        order, 1, lower, upper, jnp.sin(lower), jnp.cos(lower), jnp.sin(upper), jnp.cos(upper)
    )


def _ratio_bounds(order: int, x0: jax_NDArray, x: jax_NDArray, degree: int) -> Interval:
    """Outward bound for the remainder ratio of sin^(order) at a single point x."""
    s0, c0 = jnp.sin(x0), jnp.cos(x0)
    s, k = _derivative(order, s0, c0), _derivative(order + 1, s0, c0)
    fx = _derivative(order, jnp.sin(x), jnp.cos(x))
    return _padded(*_ratio(s, k, x - x0, degree, fx), degree)


def sin_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 sin remainder ratio."""
    return _ratio_bounds(0, x0, x, 1)


def sin_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 sin remainder ratio."""
    return _ratio_bounds(0, x0, x, 2)


def sin_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 sin remainder ratio."""
    return _ratio_bounds(0, x0, x, 3)


def _enclosure(
    order: int, name: str, degree: int, center: jax_NDArray, region: IntervalRep
) -> ElementwiseTaylorEnclosure:
    function = (jnp.sin, jnp.cos)[order]
    lower, upper = _scalar.validate(name, center, region)
    bounds = _coefficient_bounds(order, center, lower, upper, degree)
    return _scalar.assemble(function, center, region, degree, bounds.lower, bounds.upper)


degree1 = functools.partial(_enclosure, 0, "sin", 1)
degree2 = functools.partial(_enclosure, 0, "sin", 2)
degree3 = functools.partial(_enclosure, 0, "sin", 3)

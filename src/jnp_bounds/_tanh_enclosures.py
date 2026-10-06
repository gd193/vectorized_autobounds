"""Stable tanh remainder-ratio evaluation in float32 and float64.

The degree-2 remainder ratio is

    R(t) = (tanh(x0 + t) - T - S*t) / t**2,    T = tanh(x0), S = sech(x0)**2.

A literal difference quotient subtracts quantities of size S*t to recover an
O(t**2) value, so its error grows like eps/t**2. Here the cancellation is
removed symbolically. With u = tanh(t), the addition formula gives
tanh(x0 + t) - T = S*u/(1 + T*u), hence

    R = S * (A(t) - T*G(t)) / (1 + T*u),
    A = (tanh(t) - t)/t**2,    G = tanh(t)/t = 1 + t*A,    u = t*G,

exactly. At t = 0 this is -T*S = tanh''(x0)/2 with no special case.

* R(-x0, -t) = -R(x0, t) because tanh is odd. Reflecting to x0 <= 0 keeps
  T <= 0, so 1 + T*u can only cancel for large positive t, which the direct
  branch handles.
* T and S come from exp/expm1 of -2|x0|, not from 1 - T**2, which cancels in
  the tails, nor from 1 - exp, which cancels near zero.
* A is a fixed-length Taylor Horner chain for |t| <= _TANH_T_SERIES. Beyond it,
  D = tanh(x) - T = sinh(t)/(cosh(x)*cosh(x0)) is formed from negative
  exponentials whose combined exponent 2*min(max(x, x0), 0) is exact in the
  stored endpoint, so D keeps its relative accuracy when both tanh values
  round to -1. Then R = (D/t - S)/t loses at most a bounded factor.

R changes sign: tanh is inflected at 0, so the tangent at x0 crosses the curve.
Near those zeros the error is absolute, of the order of eps times the
contributing terms, so padding scales with term magnitudes rather than |R|
(as in softplus_cubic_ratio_bounds). The budgets are checked against
high-precision references; they are not a formal rounding-error proof.
"""

from __future__ import annotations

import jax.numpy as jnp

from jnp_bounds._softplus_enclosures import _horner
from jnp_bounds._tanh_coefficients import (
    _K_TANH_DIRECT,
    _K_TANH_SERIES,
    _TANH_ALPHA,
    _TANH_PEAK,
    _TANH_T_SERIES,
    _series,
)
from jnp_bounds.types import Interval, jax_NDArray


def _center_terms(a: jax_NDArray) -> tuple[jax_NDArray, jax_NDArray, jax_NDArray]:
    """For a <= 0: T = tanh(a), S = sech(a)**2, and q = exp(2a).

    T = expm1(2a)/(1 + q) has no cancellation near zero, and S = 4q/(1 + q)**2
    keeps its relative accuracy until q itself underflows.
    """
    q = jnp.exp(2 * a)
    return jnp.expm1(2 * a) / (1 + q), 4 * q / ((1 + q) * (1 + q)), q


def tanh_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 tanh remainder ratio."""
    flip = x0 > 0
    c = jnp.where(flip, -x0, x0)
    endpoint = jnp.where(flip, -x, x)
    t = endpoint - c
    T, S, q = _center_terms(c)
    big = jnp.abs(t) > _TANH_T_SERIES

    # Both arms of a select may execute. Keep the unused Horner chain in its
    # fitted domain and the unused direct arm on finite, benign arguments.
    ts = jnp.where(big, jnp.zeros_like(t), t)
    a = ts * _horner(_series(t.dtype), ts * ts)
    g = 1 + ts * a
    den = 1 + T * (ts * g)
    series = S * (a - T * g) / den
    series_scale = S * (jnp.abs(a) + jnp.abs(T) * g) / den

    # D = 2*sgn(t)*m*exp(E)/((1 + p)(1 + q)), m = -expm1(-2|t|), p = exp(-2|x|),
    # E = |t| - |x| - |x0| = 2*min(max(x, x0), 0) for x0 <= 0. exp(E) is 1, p
    # or q, so no further exponential is needed and nothing overflows.
    td = jnp.where(big, t, jnp.ones_like(t))
    xd = jnp.where(big, endpoint, c + 1)
    p = jnp.exp(-2 * jnp.abs(xd))
    m = -jnp.expm1(-2 * jnp.abs(td))
    scale = jnp.where(xd > 0, jnp.ones_like(p), jnp.where(xd > c, p, q))
    d = 2 * jnp.sign(td) * m * scale / ((1 + p) * (1 + q))
    # Two divisions avoid overflowing t**2. An overflowed t gives 0, which the
    # absolute guard covers: there |R| <= 2/t**2 + S/|t| is below tiny.
    slope = d / td
    direct = (slope - S) / td
    direct_scale = (jnp.abs(slope) + S) / jnp.abs(td)

    info = jnp.finfo(x0.dtype)
    value = jnp.where(big, direct, series)
    value = jnp.where(flip, -value, value)
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    pad = (
        jnp.where(big, _K_TANH_DIRECT * direct_scale, _K_TANH_SERIES * series_scale) * info.eps
        + 8 * info.tiny
    )
    return Interval(value - pad, value + pad)


def _second_coefficient(x: jax_NDArray) -> jax_NDArray:
    """tanh''(x)/2 = -tanh(x)*sech(x)**2, odd, from the reflected center terms."""
    T, S, _ = _center_terms(-jnp.abs(x))
    return jnp.where(x > 0, T * S, -T * S)


def tanh_coefficient_bounds(x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray) -> Interval:
    """Sharp endpoint rule where tanh'' is monotone, derivative range elsewhere.

    Theorem 1 of Streeter & Dillon on each monotone piece of tanh''; on regions
    containing a turning point +/- alpha, the range of tanh''/2 over the region
    (their Corollary 1). Assumes ordered finite endpoints containing x0.
    """
    left = tanh_ratio_bounds(x0, lower)
    right = tanh_ratio_bounds(x0, upper)
    alpha = jnp.full_like(x0, _TANH_ALPHA)
    al = jnp.nextafter(alpha, jnp.full_like(alpha, -jnp.inf))
    au = jnp.nextafter(alpha, jnp.full_like(alpha, jnp.inf))
    increasing = (upper <= -au) | (lower >= au)
    decreasing = (lower >= -al) & (upper <= al)

    dl, du = _second_coefficient(lower), _second_coefficient(upper)
    lo, hi = jnp.minimum(dl, du), jnp.maximum(dl, du)
    peak = jnp.full_like(x0, _TANH_PEAK)
    lo = jnp.where((lower <= au) & (upper >= al), -peak, lo)
    hi = jnp.where((lower <= -al) & (upper >= -au), peak, hi)
    info = jnp.finfo(x0.dtype)
    pl = 32 * info.eps * jnp.abs(lo) + 8 * info.tiny
    pu = 32 * info.eps * jnp.abs(hi) + 8 * info.tiny
    return Interval(
        jnp.where(increasing, left.lower, jnp.where(decreasing, right.lower, lo - pl)),
        jnp.where(increasing, right.upper, jnp.where(decreasing, left.upper, hi + pu)),
    )


def _sigmoid_from_tanh(bounds: Interval, dtype) -> Interval:
    """Scale a tanh ratio interval at (x0/2, x/2) to the sigmoid ratio.

    sigmoid(x) = (1 + tanh(x/2))/2 gives R_sigmoid(x0, x) = R_tanh(x0/2, x/2)/8.
    Halving and dividing by 8 are exact for normal results; one smallest-normal
    unit outward covers the inward rounding a subnormal quotient may take.
    """
    tiny = jnp.finfo(dtype).tiny
    return Interval(bounds.lower / 8 - tiny, bounds.upper / 8 + tiny)


def sigmoid_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(tanh_ratio_bounds(x0 / 2, x / 2), x0.dtype)


def sigmoid_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """tanh_coefficient_bounds at halved arguments: turning points +/- acosh(2)."""
    return _sigmoid_from_tanh(tanh_coefficient_bounds(x0 / 2, lower / 2, upper / 2), x0.dtype)

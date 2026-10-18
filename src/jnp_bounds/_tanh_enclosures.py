"""Stable tanh remainder-ratio evaluation in float32 and float64, degrees 1-3.

Degrees 1 and 3 reuse the degree-2 center terms, series table and direct
difference; see _tanh_ratio. The degree-2 remainder ratio is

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

from jnp_bounds._enclosure_numerics import _horner
from jnp_bounds._tanh_coefficients import (
    _K_TANH_DIRECT,
    _K_TANH_SERIES,
    _TANH_ALPHA,
    _TANH_BETA,
    _TANH_CUBIC_PEAK,
    _TANH_CUBIC_TROUGH,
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


def _tanh_ratio(x0: jax_NDArray, x: jax_NDArray, degree: int) -> Interval:
    """Outward bound for the degree-d tanh remainder ratio, d = 1, 2, 3.

    With A = t*P(t**2) and G = 1 + t*A, the series branch evaluates

        R1 = S*G/(1 + T*u),
        R2 = S*(A - T*G)/(1 + T*u),
        R3 = (R2 + T*S)/t = S*(P*(1 - T*t) + T**2*G)/(1 + T*u),

    exactly, so R3 subtracts no O(1) center value at small t. The direct branch
    uses the slope D/t, then R2 = (D/t - S)/t and R3 = (R2 + T*S)/t.
    R(-x0, -t) = (-1)**(d+1) * R(x0, t) because tanh is odd.
    """
    flip = x0 > 0
    c = jnp.where(flip, -x0, x0)
    endpoint = jnp.where(flip, -x, x)
    t = endpoint - c
    T, S, q = _center_terms(c)
    big = jnp.abs(t) > _TANH_T_SERIES

    # Both arms of a select may execute. Keep the unused Horner chain in its
    # fitted domain and the unused direct arm on finite, benign arguments.
    ts = jnp.where(big, jnp.zeros_like(t), t)
    pt = _horner(_series(t.dtype), ts * ts)
    a = ts * pt
    g = 1 + ts * a
    den = 1 + T * (ts * g)
    if degree == 1:
        series = S * g / den
        series_scale = series
    elif degree == 2:
        series = S * (a - T * g) / den
        series_scale = S * (jnp.abs(a) + jnp.abs(T) * g) / den
    else:
        # Genuine zeros where the third derivative at x0 vanishes: scale with
        # the summed terms.
        series = S * (pt * (1 - T * ts) + T * T * g) / den
        series_scale = S * (jnp.abs(pt) * (1 + jnp.abs(T * ts)) + T * T * g) / den

    # D = 2*sgn(t)*m*exp(E)/((1 + p)(1 + q)), m = -expm1(-2|t|), p = exp(-2|x|),
    # E = |t| - |x| - |x0| = 2*min(max(x, x0), 0) for x0 <= 0. exp(E) is 1, p
    # or q, so no further exponential is needed and nothing overflows.
    td = jnp.where(big, t, jnp.ones_like(t))
    xd = jnp.where(big, endpoint, c + 1)
    p = jnp.exp(-2 * jnp.abs(xd))
    m = -jnp.expm1(-2 * jnp.abs(td))
    scale = jnp.where(xd > 0, jnp.ones_like(p), jnp.where(xd > c, p, q))
    d = 2 * jnp.sign(td) * m * scale / ((1 + p) * (1 + q))
    # Separate divisions avoid overflowing t**d. An overflowed t gives 0, which
    # the absolute guard covers: there |R| <= 2/t**2 + S/|t| is below tiny.
    slope = d / td
    if degree == 1:
        direct, direct_scale = slope, jnp.abs(slope)
    else:
        direct = (slope - S) / td
        direct_scale = (jnp.abs(slope) + S) / jnp.abs(td)
        if degree == 3:
            direct = (direct + T * S) / td
            direct_scale = (direct_scale + jnp.abs(T) * S) / jnp.abs(td)

    info = jnp.finfo(x0.dtype)
    value = jnp.where(big, direct, series)
    if degree == 2:
        value = jnp.where(flip, -value, value)
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    pad = (
        jnp.where(big, _K_TANH_DIRECT * direct_scale, _K_TANH_SERIES * series_scale) * info.eps
        + 8 * info.tiny
    )
    lower, upper = value - pad, value + pad
    if degree == 1:
        # Secant slopes of tanh lie in (0, 1].
        lower, upper = jnp.maximum(lower, 0), jnp.minimum(upper, 1)
    return Interval(lower, upper)


def tanh_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 tanh remainder ratio."""
    return _tanh_ratio(x0, x, 2)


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


def tanh_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 tanh remainder ratio (secant slope)."""
    return _tanh_ratio(x0, x, 1)


def tanh_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 tanh remainder ratio."""
    return _tanh_ratio(x0, x, 3)


def tanh_linear_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Sharp endpoint rule where tanh' is monotone; sharp lower bound elsewhere.

    tanh' = sech**2 increases for x <= 0 and decreases for x >= 0 (Theorem 1 on
    each piece). On regions containing 0, R(x) = R(x0, x) is the mean of tanh'
    over [x0, x]. With psi = tanh' - R, R' = psi/(x - x0), and at psi = 0
    psi' = tanh'', which is negative for x > 0 and positive for x < 0. So psi
    changes sign at most once on each side, from above to below zero moving
    away from x0: R rises, then falls, and its minimum over the region is
    min(R(lower), R(upper), R(x0) = tanh'(x0)). The maximum stays tanh'(0) = 1.
    Assumes ordered finite endpoints containing x0.
    """
    left = _tanh_ratio(x0, lower, 1)
    right = _tanh_ratio(x0, upper, 1)
    center = _tanh_ratio(x0, x0, 1)
    increasing = upper <= 0
    decreasing = lower >= 0
    lo = jnp.minimum(jnp.minimum(left.lower, right.lower), center.lower)
    return Interval(
        jnp.where(increasing, left.lower, jnp.where(decreasing, right.lower, lo)),
        jnp.where(increasing, right.upper, jnp.where(decreasing, left.upper, jnp.ones_like(lo))),
    )


def _third_coefficient(x: jax_NDArray) -> tuple[jax_NDArray, jax_NDArray]:
    """f'''(x)/6 = sech**2*(3*tanh**2 - 1)/3 for tanh, even, and its term magnitude.

    It vanishes at +/- alpha, where the subtraction leaves an absolute error.
    """
    T, S, _ = _center_terms(-jnp.abs(x))
    return S * (3 * T * T - 1) / 3, S * (3 * T * T + 1) / 3


def tanh_cubic_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Sharp endpoint rule where tanh's third derivative is monotone, its range elsewhere.

    f'''' = 8*tanh*sech**2*(2 - 3*tanh**2) vanishes at 0 and +/- beta, so f'''
    increases on (-inf, -beta] and [0, beta] and decreases on [-beta, 0] and
    [beta, inf). Theorem 1 on each piece; otherwise the range of f'''/6, whose
    minimum -1/3 is at 0 and maximum 1/9 at +/- beta (Corollary 1). Assumes
    ordered finite endpoints containing x0.
    """
    left = _tanh_ratio(x0, lower, 3)
    right = _tanh_ratio(x0, upper, 3)
    beta = jnp.full_like(x0, _TANH_BETA)
    bl = jnp.nextafter(beta, jnp.full_like(beta, -jnp.inf))
    bu = jnp.nextafter(beta, jnp.full_like(beta, jnp.inf))
    increasing = (upper <= -bu) | ((lower >= 0) & (upper <= bl))
    decreasing = ((lower >= -bl) & (upper <= 0)) | (lower >= bu)

    (dl, ml), (du, mu) = _third_coefficient(lower), _third_coefficient(upper)
    lo, hi = jnp.minimum(dl, du), jnp.maximum(dl, du)
    lo = jnp.where((lower <= 0) & (upper >= 0), jnp.full_like(x0, _TANH_CUBIC_TROUGH), lo)
    hi = jnp.where(
        ((lower <= bu) & (upper >= bl)) | ((lower <= -bl) & (upper >= -bu)),
        jnp.full_like(x0, _TANH_CUBIC_PEAK),
        hi,
    )
    info = jnp.finfo(x0.dtype)
    magnitude = jnp.maximum(ml, mu)
    pl = 32 * info.eps * jnp.maximum(jnp.abs(lo), magnitude) + 8 * info.tiny
    pu = 32 * info.eps * jnp.maximum(jnp.abs(hi), magnitude) + 8 * info.tiny
    return Interval(
        jnp.where(increasing, left.lower, jnp.where(decreasing, right.lower, lo - pl)),
        jnp.where(increasing, right.upper, jnp.where(decreasing, left.upper, hi + pu)),
    )


def _sigmoid_from_tanh(bounds: Interval, dtype, degree: int = 2) -> Interval:
    """Scale a tanh ratio interval at (x0/2, x/2) to the sigmoid ratio.

    sigmoid(x) = (1 + tanh(x/2))/2 gives
    R_sigmoid(x0, x) = R_tanh(x0/2, x/2) / 2**(degree + 1).
    Halving and dividing by powers of two are exact for normal results; one
    smallest-normal unit outward covers the inward rounding a subnormal
    quotient may take.
    """
    tiny = jnp.finfo(dtype).tiny
    factor = 2 ** (degree + 1)
    return Interval(bounds.lower / factor - tiny, bounds.upper / factor + tiny)


def sigmoid_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(_tanh_ratio(x0 / 2, x / 2, 1), x0.dtype, 1)


def sigmoid_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(tanh_ratio_bounds(x0 / 2, x / 2), x0.dtype)


def sigmoid_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(_tanh_ratio(x0 / 2, x / 2, 3), x0.dtype, 3)


def sigmoid_linear_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """tanh_linear_coefficient_bounds at halved arguments: turning point 0."""
    bounds = tanh_linear_coefficient_bounds(x0 / 2, lower / 2, upper / 2)
    return _sigmoid_from_tanh(bounds, x0.dtype, 1)


def sigmoid_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """tanh_coefficient_bounds at halved arguments: turning points +/- acosh(2)."""
    return _sigmoid_from_tanh(tanh_coefficient_bounds(x0 / 2, lower / 2, upper / 2), x0.dtype)


def sigmoid_cubic_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """tanh_cubic_coefficient_bounds at halved arguments: turning points 0, +/- 2*beta."""
    bounds = tanh_cubic_coefficient_bounds(x0 / 2, lower / 2, upper / 2)
    return _sigmoid_from_tanh(bounds, x0.dtype, 3)

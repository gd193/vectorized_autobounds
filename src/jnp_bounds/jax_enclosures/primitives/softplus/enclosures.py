"""Scalar Softplus enclosures with fixed coefficients below the final degree.

Stable Softplus remainder-ratio evaluation in float32 and float64.

The remainder ratio is

    q(t) = (softplus(x0 + t) - c0 - c1*t) / t**2

A literal difference quotient has a numerator that is a difference of quantities
of size c1*t whose true value is O(t**2), so the absolute error is eps/t**2 and
the interval coefficient inverts once |t| falls below eps**(1/3).

Here the c1*t term is cancelled symbolically instead. Writing u = expm1(t),
v = s*u and s = sigmoid(x0),

    q(t)*t**2 = s*(u - t) + (log1p(v) - v)

is exact, and both summands are O(t**2) with every t**2 divisible out in closed
form, so nothing is ever subtracted at a loss. Three further rearrangements
make it accurate rather than merely stable:

* q(x0, t) = q(-x0, -t), from softplus(x) = x + softplus(-x). Flipping to
  x0 <= 0 bounds s by 1/2. Without it the s -> 1 saturation makes the two
  summands cancel to nothing.
* the leading terms of both summands are s/2 and -s**2/2, cancelling to
  s*(1-s)/2, so they are taken in closed form and only the O(t) tails are
  summed. The closed form uses 1 - s*u**2 = (1-s) + s*(1-u)*(1+u), in which
  1 - s is exact by Sterbenz for s <= 1/2 and the rest is O(t).
* the tails of (expm1(t) - t)/t**2 and (log1p(v) - v)/v**2 are fixed-length
  Horner chains over minimax coefficients fitted offline (scratch_space/
  remez.py). Below |t| = _T_SERIES they also supply expm1 itself, so that path
  calls no transcendental at all beyond the single exp for s.

The endpoints use Theorem 2 of Streeter & Dillon, widened by branch-specific
relative error budgets and an absolute underflow guard. The budgets are checked
against high-precision references; they are not a formal rounding-error proof.

Fixed coefficients are native JAX JVPs: the second is (1 - p1) * p1 for
p1 = exp(x - softplus(x)), which loses accuracy and flushes to zero for large
positive x. The scalar candidate in ``candidates`` reuses
softplus_secant from here.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.primitive_constants.softplus import (
    _B4_F32,
    _B4_F64,
    _CUBIC_T_SERIES,
    _K_DIRECT,
    _K_LINEAR,
    _K_SERIES,
    _T_SERIES,
    _coeffs,
)
from jnp_bounds.types import (
    Interval,
    MixedIntervalPolynomial,
    jax_NDArray,
)


def _reflect(
    x0: jax_NDArray,
) -> tuple[jax_NDArray, jax_NDArray, jax_NDArray]:
    """Reflected sigmoid, log normalizer, and reflection flag.

    Keep log(1 + exp(-|x0|)) rather than log(sigmoid(-|x0|)): the
    sigmoid can underflow even when the endpoint's remainder ratio is normal.
    """
    e = jnp.exp(-jnp.abs(x0))
    return e / (1 + e), jnp.log1p(e), x0 > 0


def _q_on_form(
    s: jax_NDArray,
    log_normalizer: jax_NDArray,
    t: jax_NDArray,
    endpoint: jax_NDArray,
    endpoint_correction: jax_NDArray | None = None,
) -> tuple[jax_NDArray, jax_NDArray]:
    """q(t) from q*t**2 = s*(expm1(t) - t) + (log1p(s*expm1(t)) - s*expm1(t)).

    With A~ = (expm1(t) - t)/t**2 and L~ = (log1p(v) - v)/v**2 for v = s*expm1(t),
    q = s*A~ + g**2*L~ where g = s*expm1(t)/t. Both A~ -> 1/2 and L~ -> -1/2, so
    that sum cancels to s*(1 - s)/2. The leading terms are therefore taken in
    closed form and only the O(t) tails come from the fitted polynomials, so
    every t**2 is divided out symbolically. At t = 0 the expression evaluates
    to the limit s*(1 - s)/2, subject to the dtype's underflow threshold.

    For |t| <= _T_SERIES the polynomials also supply expm1, since
    expm1(t)/t = 1 + t/2 + t**2*A(t), so that branch calls no transcendental at
    all. Past it the plain difference quotient takes over, where its error
    2*eps/|t| is already small.
    """
    big = jnp.abs(t) > _T_SERIES
    # Both arms of a select may execute. Keep the unused Horner chains in
    # their fitted domain, rather than overflowing at a large displacement.
    small_t = jnp.where(big, jnp.zeros_like(t), t)
    a_coeffs, b_coeffs = _coeffs(t.dtype)
    a = _horner(a_coeffs, small_t)
    u_t = 1 + small_t * (0.5 + small_t * a)  # expm1(t) / t
    a_tail = small_t * a  # A~(t) - 1/2
    g = s * u_t
    v = g * small_t
    l_tail = v * _horner(b_coeffs, v)  # L~(v) + 1/2
    # 1 - s*u**2 = (1 - s) + s*(1 - u)*(1 + u) with 1 - u = -t*A~. Written this
    # way the near-1/2 subtraction disappears: 1 - s is exact by Sterbenz for
    # s <= 1/2, and the rest is O(t).
    w = (1 - s) - s * small_t * (0.5 + a_tail) * (1 + u_t)
    series = s * w / 2 + s * a_tail + g * g * l_tail

    # Large |t| in one branch rather than three. With z = t + log(s),
    #     s*expm1(t) = exp(z) - s
    # exactly, and
    #     log1p(s*expm1(t)) = max(z, 0) + log1p(z >= 0 ? (1-s)*exp(-z)
    #                                                  : exp(z) - s),
    # since exp(z) - s + 1 = exp(z)*(1 + (1-s)*exp(-z)). Both arms take
    # exp(-|z|), so this is one exp and one log1p for either sign of t.
    # Form z from the reflected endpoint, NOT t + log(s). This retains the
    # endpoint when x-x0 rounds away x, and works even if s underflows to zero.
    # The subtraction exp(z) - s is safe because |t| > _T_SERIES keeps exp(t)
    # away from 1. The unselected direct arm uses finite, benign arguments.
    t_safe = jnp.where(big, t, jnp.ones_like(t))
    z = jnp.where(big, endpoint - log_normalizer, jnp.zeros_like(t))
    ez = jnp.exp(-jnp.abs(z))
    if endpoint_correction is not None:
        # An independently evaluated displacement can retain bits lost by
        # adding the center. Correct exp(z) on the negative tail without
        # letting a product of exponentials fold back into one argument.
        correction = jnp.where(big & (endpoint <= 0), endpoint_correction, 0)
        ez = ez + ez * jnp.expm1(correction)
    log_delta = jnp.maximum(z, 0.0) + jnp.log1p(jnp.where(z >= 0, (1 - s) * ez, ez - s))
    # Two divisions avoid overflowing t**2 or s*t for finite endpoints.
    direct = (log_delta / t_safe - s) / t_safe
    return jnp.where(big, direct, series), big


def softplus_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 Softplus remainder ratio."""
    return quadratic_ratio_bounds(x0, x, x - x0)


def quadratic_ratio_bounds(x0, x, t):
    """Quadratic ratio with a separately evaluated displacement."""
    s, log_normalizer, flip = _reflect(x0)
    c, endpoint = -jnp.abs(x0), jnp.where(flip, -x, x)
    reflected = jnp.where(flip, -t, t)
    close = (endpoint <= 0) & (endpoint >= 2 * c) & (c >= 2 * endpoint)
    correction = jnp.where(close, reflected - (endpoint - c), 0)
    value, big = _q_on_form(s, log_normalizer, reflected, endpoint, correction)
    info = jnp.finfo(x0.dtype)
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    # For |t|>=8 the direct subtraction is well conditioned. For negative t,
    # |log_delta/t| <= (2*log(2)/8)*s. For positive t, concavity in s<=1/2
    # gives log_delta/t >= 2*(1-log(2)/8)*s. Keep the existing wider budget
    # near the series switch, where cancellation in the libm calls matters.
    budget = jnp.where(big, jnp.where(jnp.abs(t) >= 8, 32, _K_DIRECT), _K_SERIES)
    pad = budget * info.eps * jnp.abs(value) + 8 * info.tiny
    return Interval(jnp.maximum(value - pad, 0), value + pad)


def softplus_secant(x: jax_NDArray, y: jax_NDArray) -> jax_NDArray:
    """Stable point secant, not a directed-rounded interval operation.

    sp(t)=max(t,0)+log1p(exp(-abs(t))). Factor the difference of
    the two log1p terms; log1p(v)/v has continuous value 1 at zero.
    Symmetric in x,y. Finite endpoints only; native underflow still applies.
    """
    lo, hi = jnp.minimum(x, y), jnp.maximum(x, y)
    al, ah = jnp.abs(lo), jnp.abs(hi)
    gap = jnp.abs(ah - al)
    e = jnp.exp(-jnp.minimum(al, ah))
    m = -jnp.expm1(-gap)
    a = e / (1 + e * (1 - m))
    v = a * m
    log_ratio = jnp.log1p(v) / jnp.where(v == 0, 1, v)
    log_ratio = jnp.where(v == 0, 1, log_ratio)
    h = hi - lo
    # Opposite extreme finite endpoints may overflow their difference.
    scale = jnp.where(jnp.isinf(h), 0.5, 1)
    h = jnp.where(jnp.isinf(h), hi * 0.5 - lo * 0.5, h)
    safe_h = jnp.where(h == 0, 1, h)
    relu_slope = jnp.where(lo >= 0, 1, jnp.where(hi <= 0, 0, hi * scale / safe_h))
    correction = a * (m * scale / safe_h) * log_ratio
    value = relu_slope + jnp.where(al >= ah, correction, -correction)
    at_equal = jnp.where(lo >= 0, 1 / (1 + e), e / (1 + e))
    return jnp.where(h == 0, at_equal, value)


def softplus_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Degree-1 endpoint slope with measured outward/FTZ allowances (_K_LINEAR).

    The reference is the mathematical secant at stored endpoints. As with the
    quadratic evaluator, these allowances are not a formal rounding proof.
    """
    value = softplus_secant(x0, x)
    info = jnp.finfo(x0.dtype)
    pad = _K_LINEAR * info.eps * jnp.abs(value) + 8 * info.tiny
    return Interval(jnp.maximum(0, value - pad), jnp.minimum(1, value + pad))


def softplus_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Stable signed R3=(sp(x)-T2(x;x0))/(x-x0)³, including its limit.

    Reflect to a nonpositive center. Cancel all small-displacement divisions
    symbolically with anchored order-four tails; pad by contributing term
    magnitudes rather than |R3|, which can vanish away from the center.
    """
    s, normalizer, flip = _reflect(x0)
    t = jnp.where(flip, -(x - x0), x - x0)
    endpoint = jnp.where(flip, -x, x)
    big = jnp.abs(t) > _CUBIC_T_SERIES
    ts = jnp.where(big, jnp.zeros_like(t), t)
    f32 = x0.dtype == jnp.float32
    ac = tuple(1 / math.factorial(i) for i in range(4, 13 if f32 else 19))
    bc = _B4_F32 if f32 else _B4_F64
    a4 = _horner(ac, ts)
    a3 = 1 / 6 + ts * a4
    e = 0.5 + ts * a3
    h = 1 + ts * e
    v = s * ts * h
    b4 = _horner(bc, v)
    k = s * (1 - s) / 2
    # tanh avoids 1-2*s cancellation near the inflection center.
    k3 = (k / 3) * jnp.tanh(jnp.abs(x0) / 2)
    b = -s * (2 * a3 + e * e) / 2
    c = s * s * e * (h * h + h + 1) / 3
    d = s**3 * h**4 * b4
    series = k3 + ts * s * (a4 + b + c + d)

    # Reuse the stable quadratic evaluator on benign inactive arguments.
    td = jnp.where(big, t, jnp.ones_like(t))
    xd = jnp.where(big, endpoint, -jnp.abs(x0) + 1)
    q2, direct2 = _q_on_form(s, normalizer, td, xd)
    direct = (q2 - k) / td
    info = jnp.finfo(x0.dtype)
    series_scale = jnp.abs(k3) + jnp.abs(ts * s) * (
        jnp.abs(a4) + jnp.abs(b) + jnp.abs(c) + jnp.abs(d)
    )
    fitting = (2e-11 if f32 else 2e-22) * jnp.abs(ts * s**4 * h**4)
    series_pad = 24 * info.eps * series_scale + fitting
    # Include q2's error, k construction and the subtraction/division.
    direct_pad = (
        info.eps
        * ((jnp.where(direct2, _K_DIRECT, _K_SERIES) + 4) * jnp.abs(q2) + 4 * jnp.abs(k))
        / jnp.abs(td)
    )
    value = jnp.where(big, direct, series)
    value = jnp.where(flip, -value, value)
    pad = jnp.where(big, direct_pad, series_pad) + 16 * info.tiny
    return Interval(value - pad, value + pad)


def softplus_cubic_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Sharp monotone-region endpoint rule, derivative-range fallback elsewhere.

    Assumes ordered finite endpoints containing x0. Turning points of sp'''
    are ±acosh(2); they are not turning points of the normalized remainder.
    """
    left = softplus_cubic_ratio_bounds(x0, lower)
    right = softplus_cubic_ratio_bounds(x0, upper)
    alpha = jnp.full_like(x0, 1.3169578969248167)
    al = jnp.nextafter(alpha, jnp.full_like(alpha, -jnp.inf))
    au = jnp.nextafter(alpha, jnp.full_like(alpha, jnp.inf))
    increasing = (upper <= -au) | (lower >= au)
    decreasing = (lower >= -al) & (upper <= al)

    def derivative_ratio(x: jax_NDArray) -> jax_NDArray:
        s, _, _ = _reflect(x)
        return -(s * (1 - s) / 6) * jnp.tanh(x / 2)

    dl, du = derivative_ratio(lower), derivative_ratio(upper)
    lo, hi = jnp.minimum(dl, du), jnp.maximum(dl, du)
    peak = jnp.full_like(x0, 0.016037507477489603)  # sqrt(3)/108
    lo = jnp.where((lower <= au) & (upper >= al), -peak, lo)
    hi = jnp.where((lower <= -al) & (upper >= -au), peak, hi)
    info = jnp.finfo(x0.dtype)
    pl = 32 * info.eps * jnp.abs(lo) + 8 * info.tiny
    pu = 32 * info.eps * jnp.abs(hi) + 8 * info.tiny
    return Interval(
        jnp.where(increasing, left.lower, jnp.where(decreasing, right.lower, lo - pl)),
        jnp.where(increasing, right.upper, jnp.where(decreasing, left.upper, hi + pu)),
    )


def _linear_coefficient_bounds(center, lower, upper):
    left = softplus_linear_ratio_bounds(center, lower)
    right = softplus_linear_ratio_bounds(center, upper)
    return Interval(left.lower, right.upper)


def _quadratic_coefficient_bounds(center, lower, upper):
    middle = jnp.clip(-center, lower, upper)
    left = softplus_ratio_bounds(center, lower)
    right = softplus_ratio_bounds(center, upper)
    peak = softplus_ratio_bounds(center, middle)
    return Interval(jnp.minimum(left.lower, right.lower), peak.upper)


SPECS = _scalar.specs(
    "Softplus",
    jax.nn.softplus,
    (
        (1, _linear_coefficient_bounds, softplus_linear_ratio_bounds),
        (2, _quadratic_coefficient_bounds, softplus_ratio_bounds),
        (3, softplus_cubic_coefficient_bounds, softplus_cubic_ratio_bounds),
    ),
)


def degree0(center, region):
    """Range enclosure retained for the degree-zero public scalar request."""
    lower, upper = _scalar.validate("Softplus", center, region)
    return MixedIntervalPolynomial(
        jnp.zeros((0, *center.shape), dtype=center.dtype),
        ia.from_endpoints(
            jnp.expand_dims(jnp.broadcast_to(jax.nn.softplus(lower), center.shape), 0),
            jnp.expand_dims(jnp.broadcast_to(jax.nn.softplus(upper), center.shape), 0),
            like=region,
        ),
        dim=1,
    )

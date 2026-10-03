"""Stable Softplus remainder-ratio evaluation in float32 and float64.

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
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from jnp_bounds.types import Interval, jax_NDArray

_T_SERIES = 1.0

# Minimax coefficients for the order-2 tails, fitted offline by
# scratch_space/remez.py and pasted here as literals. One set per dtype: float32
# coefficients cannot beat their own 6e-8 rounding, so a float64-grade table
# there is nine dead digits and twice the Horner length (A 12 -> 6, B 24 -> 12).
# Taylor would need degree 230 for B on this range; that gap is why the fits
# exist at all.
_A_COEFFS_F64 = (
    0.16666666666666666,
    0.04166666666666652,
    0.008333333333333484,
    0.001388888888893097,
    0.00019841269841106924,
    2.4801587267731666e-05,
    2.7557319284363667e-06,
    2.755733087900299e-07,
    2.5052099721885732e-08,
    2.087480926186211e-09,
    1.605928029194286e-10,
    1.1626703822105773e-11,
    7.69274171089364e-13,
)
_B_COEFFS_F64 = (
    0.33333333333333337,
    -0.24999999999999842,
    0.19999999999996862,
    -0.16666666666722316,
    0.14285714286405643,
    -0.12499999994849666,
    0.11111111050035091,
    -0.10000000161972199,
    0.09090911772418794,
    -0.08333333527379141,
    0.07692245868785473,
    -0.07142735657990074,
    0.06667351628046332,
    -0.06252799277800544,
    0.05881019189685607,
    -0.055299667726907684,
    0.052213806714383325,
    -0.050604535542919646,
    0.050795168157480565,
    -0.04961588605025418,
    0.04194471521392114,
    -0.027405520433108413,
    0.012505019340052237,
    -0.003495400419647006,
    0.0004479631609458161,
)
_A_COEFFS_F32 = (
    0.1666666716337204,
    0.04166669771075249,
    0.008333323523402214,
    0.0013886471278965473,
    0.00019842393521685153,
    2.5286501113441773e-05,
    2.777592726488365e-06,
)
_B_COEFFS_F32 = (
    0.3333333432674408,
    -0.24999995529651642,
    0.1999998837709427,
    -0.16667048633098602,
    0.14286905527114868,
    -0.12490655481815338,
    0.11071453988552094,
    -0.1004757434129715,
    0.09541276842355728,
    -0.08901486545801163,
    0.06725998222827911,
    -0.03245072811841965,
    0.007078911177814007,
)


# Outward widening, as a multiple of eps applied relatively: k*eps*|q| is
# between k and 2k ulp, so k bounds the covered error in ulp. Branch-dependent
# because the two paths fail differently.
#
# Series: scratch-space measurements found worst errors of 3.9 ulp (float32)
# and 5.0 (float64). Backend/FMA differences still require regression coverage.
#
# Direct: measured 11 ulp on GPU but 252 on CPU, because JAX's CPU log1p/expm1
# are far looser than the GPU's (numpy's own are exact here). The bound has to
# cover the worst supported backend. It costs nothing: this branch runs only for
# |t| > _T_SERIES, where the sharp width is ~1e-2 and 512 ulp is ~7e-15.
_K_SERIES = 8
_K_DIRECT = 512


_CUBIC_T_SERIES = 0.5
# B4(v) = (log1p(v)-v+v²/2-v³/3)/v⁴. Offline 100-digit
# Chebyshev fits on [(exp(-1/2)-1)/2, (exp(1/2)-1)/2]. Estimated
# absolute fitting errors: 1.82e-11 / 1.41e-22 (before dtype rounding).
_B4_F32 = (
    -0.2500000000061109,
    0.19999999940953028,
    -0.16666666002217218,
    0.14285731739841423,
    -0.1250013200890463,
    0.11109810377015474,
    -0.09990301918047155,
    0.0911951833898822,
    -0.08623055629725421,
    0.07811233234162064,
    -0.04386242156309289,
)
_B4_F64 = (
    -0.25,
    0.2,
    -0.16666666666666666,
    0.14285714285714285,
    -0.12499999999999979,
    0.11111111111111538,
    -0.1000000000000641,
    0.09090909090840728,
    -0.0833333333231883,
    0.0769230769753624,
    -0.07142857235251372,
    0.06666666510491445,
    -0.06249994971404997,
    0.058823495150819874,
    -0.05555716494583445,
    0.052635704675891175,
    -0.04997293204615231,
    0.04749126103434116,
    -0.045578957585400606,
    0.04517252349436072,
    -0.04411911046910989,
    0.03401799870812416,
    -0.013559241857914728,
)


def _coeffs(dtype: jnp.dtype) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(A, B) tables for the working dtype, resolved at trace time."""
    if dtype == jnp.float32:
        return _A_COEFFS_F32, _B_COEFFS_F32
    return _A_COEFFS_F64, _B_COEFFS_F64


def _reflect(
    x0: jax_NDArray,
) -> tuple[jax_NDArray, jax_NDArray, jax_NDArray]:
    """Reflected sigmoid, log normalizer, and reflection flag.

    Keep log(1 + exp(-|x0|)) rather than log(sigmoid(-|x0|)): the
    sigmoid can underflow even when the endpoint's remainder ratio is normal.
    """
    e = jnp.exp(-jnp.abs(x0))
    return e / (1 + e), jnp.log1p(e), x0 > 0


def _horner(coeffs: tuple[float, ...], z: jax_NDArray) -> jax_NDArray:
    """sum_j coeffs[j] * z**j, unrolled at trace time into a plain FMA chain."""
    acc = jnp.full_like(z, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        acc = acc * z + c
    return acc


def _q_on_form(
    s: jax_NDArray,
    log_normalizer: jax_NDArray,
    t: jax_NDArray,
    endpoint: jax_NDArray,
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
    log_delta = jnp.maximum(z, 0.0) + jnp.log1p(jnp.where(z >= 0, (1 - s) * ez, ez - s))
    # Two divisions avoid overflowing t**2 or s*t for finite endpoints.
    direct = (log_delta / t_safe - s) / t_safe
    return jnp.where(big, direct, series), big


def softplus_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 Softplus remainder ratio."""
    s, log_normalizer, flip = _reflect(x0)
    t = x - x0
    value, big = _q_on_form(s, log_normalizer, jnp.where(flip, -t, t), jnp.where(flip, -x, x))
    info = jnp.finfo(x0.dtype)
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    pad = jnp.where(big, _K_DIRECT, _K_SERIES) * info.eps * jnp.abs(value) + 8 * info.tiny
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
    """Degree-1 endpoint slope with empirical outward/FTZ allowances.

    The reference is the mathematical secant at stored endpoints. As with the
    quadratic evaluator, these allowances are not a formal rounding proof.
    """
    value = softplus_secant(x0, x)
    info = jnp.finfo(x0.dtype)
    pad = 64 * info.eps * jnp.abs(value) + 8 * info.tiny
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

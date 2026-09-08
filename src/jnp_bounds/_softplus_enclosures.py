"""Stable degree-2 Softplus remainder-ratio evaluation.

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


def _coeffs(dtype: jnp.dtype) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """(A, B) tables for the working dtype, resolved at trace time."""
    if dtype == jnp.float32:
        return _A_COEFFS_F32, _B_COEFFS_F32
    return _A_COEFFS_F64, _B_COEFFS_F64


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

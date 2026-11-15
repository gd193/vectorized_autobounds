"""Scalar exp enclosures with fixed coefficients below the final degree.

Stable exp remainder-ratio evaluation in float32 and float64.

The degree-d remainder ratio, with t = x - x0, is

    R(x0, x) = (exp(x) - T_{d-1}(x)) / t**d = exp(x0) * E_d(t),
    E_d(t) = (exp(t) - sum_{k<d} t**k/k!) / t**d = sum_{j>=0} t**j/(d+j)!,

with E_d(0) = 1/d!. Every derivative of exp is increasing, so R increases in x
and the sharp top coefficient on [lower, upper] is [R(x0, lower), R(x0, upper)]
(Theorem 1 of Streeter & Dillon). E_d > 0, so R > 0 and zero is always a valid
lower bound.

* |t| <= _EXP_T_SERIES: the series itself, a fixed-length Horner chain. Its
  terms decay at least like 1/(d+j)!, so it has no cancellation.
* t < -_EXP_T_SERIES: E_1 = expm1(t)/t, then E_k = (E_{k-1} - 1/(k-1)!)/t.
  For t <= -1 the subtraction loses at most a bounded factor.
* t > _EXP_T_SERIES: the same recursion on Q_k = exp(-t)*E_k, seeded by
  -expm1(-t)/t, so nothing overflows; then R = exp(x)*Q_d uses the stored
  endpoint x rather than the rounded t. Q_d ~ 1/t**d is insensitive to the
  rounding of t, whereas exp(x0)*E_d(t) would amplify it by |t|.

exp(a)*F is formed as (h*F)*h with h = exp(a/2), so it overflows only when the
ratio itself is out of range, and underflows only below the absolute guard.
Padding scales with the summed magnitudes of the contributing terms (as in
tanh.enclosures). The budgets are checked against high-precision references;
they are not a formal rounding-error proof.
"""

import functools
from math import factorial

import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.primitive_constants.exp import _EXP_T_SERIES, _K_EXP, _series
from jnp_bounds.types import Interval, jax_NDArray


def _ratio_bounds(x0: jax_NDArray, x: jax_NDArray, degree: int) -> Interval:
    t = x - x0
    small = jnp.abs(t) <= _EXP_T_SERIES
    positive = t > _EXP_T_SERIES

    # Both arms of a select may execute. Keep each arm on benign arguments.
    ts = jnp.where(small, t, jnp.zeros_like(t))
    coeffs = _series(degree, np.dtype(x0.dtype))
    series = _horner(coeffs, ts)
    series_scale = _horner(coeffs, jnp.abs(ts))

    tn = jnp.where(small | positive, -2 * jnp.ones_like(t), t)
    negative = jnp.expm1(tn) / tn
    negative_scale = negative
    tp = jnp.where(positive, t, 2 * jnp.ones_like(t))
    m = jnp.exp(-tp)
    scaled = -jnp.expm1(-tp) / tp
    scaled_scale = scaled
    for k in range(2, degree + 1):
        c = 1 / factorial(k - 1)
        negative, negative_scale = (negative - c) / tn, (negative_scale + c) / -tn
        scaled, scaled_scale = (scaled - m * c) / tp, (scaled_scale + m * c) / tp

    factor = jnp.where(positive, scaled, jnp.where(small, series, negative))
    scale = jnp.where(positive, scaled_scale, jnp.where(small, series_scale, negative_scale))
    h = jnp.exp(jnp.where(positive, x, x0) / 2)
    value = (h * factor) * h

    info = jnp.finfo(x0.dtype)
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    pad = _K_EXP * info.eps * (scale / factor) * value + 8 * info.tiny
    # An overflowed value means the exact product of the rounded factors is at
    # least max, so R itself is at least max*(1 - K*eps). NaN (inf * 0, only
    # for unrepresentable regions) keeps the always-valid [0, inf].
    lower = jnp.where(
        jnp.isinf(value), info.max * (1 - _K_EXP * info.eps), jnp.maximum(value - pad, 0)
    )
    lower = jnp.where(jnp.isnan(value), jnp.zeros_like(value), lower)
    upper = jnp.where(jnp.isnan(value), jnp.full_like(value, jnp.inf), value + pad)
    return Interval(lower, upper)


def exp_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 exp remainder ratio."""
    return _ratio_bounds(x0, x, 1)


def exp_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 exp remainder ratio."""
    return _ratio_bounds(x0, x, 2)


def exp_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 exp remainder ratio."""
    return _ratio_bounds(x0, x, 3)


def exp_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray, degree: int
) -> Interval:
    """Sharp endpoint rule; assumes ordered finite endpoints containing x0."""
    return Interval(_ratio_bounds(x0, lower, degree).lower, _ratio_bounds(x0, upper, degree).upper)


SPECS = _scalar.specs(
    "exp",
    jnp.exp,
    (
        (degree, functools.partial(exp_coefficient_bounds, degree=degree), ratio)
        for degree, ratio in enumerate(
            (exp_linear_ratio_bounds, exp_ratio_bounds, exp_cubic_ratio_bounds), start=1
        )
    ),
)


def value_range(region):
    """Monotone image using the existing padded degree-one derivative limit."""
    lo, hi = ia.endpoints(region)
    return ia.from_endpoints(
        exp_linear_ratio_bounds(lo, lo).lower, exp_linear_ratio_bounds(hi, hi).upper
    )

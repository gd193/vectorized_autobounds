"""Stable log remainder ratios for degrees 1–3 on x0, x > 0.

For z = x - x0 and t = x/x0 - 1, R_d = (log(x) - T_{d-1}(x))/z**d
= x0**-d * L_d(t), where L_d(t) = (log1p(t) - sum_{k<d} (-1)**(k+1)*t**k/k)/t**d
and L_d(0) = (-1)**(d+1)/d. Monotonicity gives the sharp endpoint rule:
reverse endpoints for odd degrees (Streeter & Dillon, Theorem 1, Table 1).

The near-center arm uses log1p(t) = 2*atanh(t/(2+t)) and positive-term
series to avoid cancellation. Outside it, R_1 = log(x/x0)/z and
R_k = (R_{k-1} - a_{k-1})/z; extreme x/x0 uses log(x) - log(x0).
Computing t as x/x0 - 1 avoids a difference flushed to zero. Bit classification
recognizes positive subnormals, which receive a sign-only bound. Overflow
receives a representable bound; magnitude-based padding uses sampled error
budgets, not a formal rounding proof. Invalid domains make every coefficient NaN.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.primitive_constants.log import _K_LOG, _LOG_T_HIGH, _LOG_T_LOW, _series
from jnp_bounds.types import ElementwiseTaylorEnclosure, Interval, IntervalRep, jax_NDArray


def _atanh_series(t, offset):
    m = 1 / (2 + t)
    s = t * m
    series = _horner(_series(offset, np.dtype(t.dtype)), s * s)
    return m, series if offset == 1 else 2 * (m * m * m) * series


def _ratio_bounds(x0: jax_NDArray, x: jax_NDArray, degree: int) -> Interval:
    dtype = np.dtype(x0.dtype)
    info = jnp.finfo(x0.dtype)
    unsigned = np.dtype("uint32" if dtype == np.dtype("float32") else "uint64")
    center_bits = jax.lax.bitcast_convert_type(x0, unsigned)
    endpoint_bits = jax.lax.bitcast_convert_type(x, unsigned)
    inf_bits = np.asarray(np.inf, dtype=dtype).view(unsigned).item()
    tiny_bits = np.asarray(info.tiny, dtype=dtype).view(unsigned).item()
    valid = (
        (center_bits > 0)
        & (center_bits < inf_bits)
        & (endpoint_bits > 0)
        & (endpoint_bits < inf_bits)
    )
    has_subnormal_input = (center_bits < tiny_bits) | (endpoint_bits < tiny_bits)
    one = jnp.ones_like(x0)
    # Both arms of a select may execute. Keep each arm on benign arguments.
    normal_inputs = valid & ~has_subnormal_input
    center = jnp.where(normal_inputs, x0, one)
    x = jnp.where(normal_inputs, x, one)
    t = x / center - 1
    use_series = (t >= _LOG_T_LOW) & (t <= _LOG_T_HIGH)

    series_t = jnp.where(use_series, t, jnp.zeros_like(t))
    m, series = _atanh_series(series_t, 1 if degree == 1 else 3)
    if degree == 1:
        series_ratio = 2 * m * series
        series_scale = series_ratio
    else:
        tail = series
        if degree == 2:
            series_ratio = series_t * tail - m
            series_scale = jnp.abs(series_t) * tail + m
        else:
            series_ratio = m / 2 + tail
            series_scale = series_ratio
    for _ in range(degree):
        series_ratio = series_ratio / center
        series_scale = series_scale / center

    # Keep the recurrence away from its singularity when the series is selected.
    far_center = jnp.where(use_series, one, center)
    far_x = jnp.where(use_series, 4 * one, x)
    input_ratio = far_x / far_center
    ratio_is_normal = (input_ratio >= info.tiny) & (input_ratio <= info.max)
    log_x = jnp.log(far_x)
    log_center = jnp.log(far_center)
    log_ratio = jnp.where(
        ratio_is_normal,
        jnp.log(jnp.where(ratio_is_normal, input_ratio, one)),
        log_x - log_center,
    )
    log_scale = jnp.where(ratio_is_normal, jnp.abs(log_ratio), jnp.abs(log_x) + jnp.abs(log_center))
    delta = far_x - far_center
    inverse_center = 1 / far_center
    recurrence_ratio = log_ratio / delta
    recurrence_scale = log_scale / jnp.abs(delta)
    if degree >= 2:
        recurrence_ratio = (recurrence_ratio - inverse_center) / delta
        recurrence_scale = (recurrence_scale + inverse_center) / jnp.abs(delta)
    if degree == 3:
        cubic_correction = (inverse_center / delta) * (inverse_center / 2)
        recurrence_ratio = recurrence_ratio / delta + cubic_correction
        recurrence_scale = recurrence_scale / jnp.abs(delta) + jnp.abs(cubic_correction)

    value = jnp.where(use_series, series_ratio, recurrence_ratio)
    scale = jnp.where(use_series, series_scale, recurrence_scale)
    # Relative widening cannot cover values flushed to zero. Use the smallest
    # NORMAL value for the absolute guard: GPU arithmetic may flush subnormals.
    pad = _K_LOG * info.eps * scale + 8 * info.tiny
    # Overflow proves |R| >= max*(1 - K*eps); R has the sign of L_d.
    sign = -1 if degree == 2 else 1
    overflow_bound = sign * info.max * (1 - _K_LOG * info.eps)
    lower, upper = value - pad, value + pad
    infinite = jnp.isinf(value)
    lower = jnp.where(infinite & (value > 0), overflow_bound, lower)
    upper = jnp.where(infinite & (value < 0), overflow_bound, upper)
    zero, signed_inf = jnp.zeros_like(value), jnp.full_like(value, sign * jnp.inf)
    use_sign_only_bound = has_subnormal_input | jnp.isnan(value)
    lower = jnp.where(use_sign_only_bound, jnp.minimum(zero, signed_inf), lower)
    upper = jnp.where(use_sign_only_bound, jnp.maximum(zero, signed_inf), upper)
    nan = jnp.full_like(value, jnp.nan)
    return Interval(jnp.where(valid, lower, nan), jnp.where(valid, upper, nan))


def log_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 log remainder ratio."""
    return _ratio_bounds(x0, x, 1)


def log_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 log remainder ratio."""
    return _ratio_bounds(x0, x, 2)


def log_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 log remainder ratio."""
    return _ratio_bounds(x0, x, 3)


def log_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray, degree: int
) -> Interval:
    """Sharp endpoint rule (Table 1); assumes ordered endpoints containing x0."""
    if degree % 2:
        return Interval(
            _ratio_bounds(x0, upper, degree).lower, _ratio_bounds(x0, lower, degree).upper
        )
    return Interval(_ratio_bounds(x0, lower, degree).lower, _ratio_bounds(x0, upper, degree).upper)


_validate = functools.partial(_scalar.validate, "log")
_assemble = functools.partial(_scalar.assemble, jnp.log)


def _enclosure(degree: int, center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    # A region meeting x <= 0 has no finite enclosure: a NaN center makes every
    # native coefficient and both ratio bounds NaN, lane by lane. The region
    # contains the center, so lower > 0 also covers it.
    center = jnp.where(lower > 0, center, jnp.full_like(center, jnp.nan))
    bounds = log_coefficient_bounds(center, lower, upper, degree)
    return _assemble(center, region, degree, bounds.lower, bounds.upper)


degree1 = functools.partial(_enclosure, 1)
degree2 = functools.partial(_enclosure, 2)
degree3 = functools.partial(_enclosure, 3)


def value_range(region):
    """Monotone image via log(x)=secant(1,x)*(x-1), including x=1."""

    def endpoint(x):
        one = jnp.ones_like(x)
        ratio = log_linear_ratio_bounds(one, x)
        return ia.multiply_finite_normal(ratio, ia.subtract(ia.from_point(x), one))

    lo, hi = ia.endpoints(region)
    return ia.from_endpoints(endpoint(lo).lower, endpoint(hi).upper)

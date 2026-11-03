"""Exact GELU: R_d = x0*R_Phi,d + R_Phi,d-1, with fixed native JAX coefficients.

Top bounds use Streeter & Dillon's endpoint/turning-point rules and the symmetric
quadratic rule on [-2, 2]. Rounding budgets are sampled estimates, not proofs.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp

from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives._composition import derivative_range_from_ratios
from jnp_bounds.jax_enclosures.primitives._numerics import (
    _endpoint_or_range,
    _guard,
    _linear_coefficient_bounds,
)
from jnp_bounds.primitive_constants import gelu as source
from jnp_bounds.types import ElementwiseTaylorEnclosure, Interval, IntervalRep, jax_NDArray

_INV_SQRT_2PI = 1 / math.sqrt(2 * math.pi)


def _tail(y: jax_NDArray) -> tuple[jax_NDArray, jax_NDArray]:
    """Phi(-|y|) and absolute error, including erfc argument conditioning."""
    a = jnp.abs(y)
    q = jax.lax.erfc(a * math.sqrt(0.5)) / 2
    m = jnp.minimum(a, source._GELU_CLAMP)
    eps = jnp.finfo(y.dtype).eps
    return q, (source._K_GELU_ERFC + source._K_GELU_ERFC_ARG * m * m) * eps * q + _guard(y.dtype)


def _cdf(x: jax_NDArray) -> tuple[jax_NDArray, jax_NDArray]:
    """Phi(x) and absolute error, evaluated from the nearer tail."""
    q, error = _tail(x)
    value = jnp.where(x > 0, 1 - q, q)
    return value, error + jnp.where(x > 0, jnp.finfo(x.dtype).eps * value, 0)


def _cdf_ratios(
    x0: jax_NDArray, x: jax_NDArray, degree: int
) -> tuple[tuple[jax_NDArray, jax_NDArray], tuple[jax_NDArray, jax_NDArray]]:
    """(value, absolute error) for R_Phi,d and R_Phi,d-1, d = 1, 2, 3.

    Reflect to c <= 0. Near c, use the Gaussian-density recurrence
    (k+1)*b_(k+1) = -c*b_k - b_(k-1); replacing minus with plus bounds term
    magnitudes. Away from c, divide erfc-tail differences successively by x-c,
    propagating operand errors. The degree-0 result is the unreflected Phi(x).
    """
    dtype = x0.dtype
    eps, guard = jnp.finfo(dtype).eps, _guard(dtype)
    flip = x0 > 0
    c = jnp.where(flip, -x0, x0)
    endpoint = jnp.where(flip, -x, x)
    t = endpoint - c
    m = jnp.minimum(-c, source._GELU_CLAMP)
    density = jnp.exp(-(m * m) / 2) * _INV_SQRT_2PI
    density_error = (source._K_GELU_DENSITY + m * m) * eps * density + guard
    use_direct = jnp.abs(t) * jnp.maximum(m, 1) > source._GELU_T_SERIES

    # Keep unused select arms finite.
    series_offset = jnp.where(use_direct, jnp.zeros_like(t), t)
    terms = source._GELU_SERIES_TERMS_F32 if dtype == jnp.float32 else source._GELU_SERIES_TERMS_F64
    # b and its majorant u run up to b_(n-1) for the term n; the sum runs forward
    # with powers of t, as in the Warp device function.
    b, b_prev = jnp.ones_like(m), jnp.zeros_like(m)
    u, u_prev = jnp.ones_like(m), jnp.zeros_like(m)
    for k in range(1, degree):
        b, b_prev = (m * b - b_prev) * (1 / k), b
        u, u_prev = (m * u + u_prev) * (1 / k), u
    series_value, series_scale = b * (1 / degree), u * (1 / degree)
    # b_(d-2)/(d-1) and its majorant: the first coefficient of the d-1 sum.
    first_value = b_prev * (1 / max(degree - 1, 1))
    first_scale = u_prev * (1 / max(degree - 1, 1))
    power, absolute_power = jnp.ones_like(series_offset), jnp.ones_like(series_offset)
    for k in range(degree, terms):
        b, b_prev = (m * b - b_prev) * (1 / k), b
        u, u_prev = (m * u + u_prev) * (1 / k), u
        power, absolute_power = power * series_offset, absolute_power * jnp.abs(series_offset)
        series_value, series_scale = (
            series_value + b * (1 / (k + 1)) * power,
            series_scale + u * (1 / (k + 1)) * absolute_power,
        )
    series_error_scale = density_error + source._K_GELU_SERIES * eps * density
    series = {degree: (density * series_value, series_error_scale * series_scale)}
    if degree > 1:
        series_value, series_scale = (
            first_value + series_offset * series_value,
            first_scale + jnp.abs(series_offset) * series_scale,
        )
        series[degree - 1] = (density * series_value, series_error_scale * series_scale)

    direct_offset = jnp.where(use_direct, t, jnp.ones_like(t))
    direct_endpoint = jnp.where(use_direct, endpoint, c + 1)
    qx, ex = _tail(direct_endpoint)
    qc, ec = _tail(c)
    positive = direct_endpoint > 0
    d = jnp.where(positive, (1 - qx) - qc, qx - qc)
    error = ex + ec + eps * (jnp.abs(d) + jnp.where(positive, 1, 0))
    # Separate divisions avoid overflowing t**d.
    span = jnp.abs(direct_offset)
    r1 = d / direct_offset
    e1 = error / span + eps * jnp.abs(r1)
    direct = {1: (r1, e1)}
    if degree >= 2:
        r2 = (r1 - density) / direct_offset
        e2 = (e1 + density_error + eps * (jnp.abs(r1) + density)) / span + eps * jnp.abs(r2)
        direct[2] = (r2, e2)
    if degree == 3:
        correction = c * density / 2
        correction_error = m * density_error / 2 + eps * jnp.abs(correction)
        r3 = (r2 + correction) / direct_offset
        e3 = (
            e2 + correction_error + eps * (jnp.abs(r2) + jnp.abs(correction))
        ) / span + eps * jnp.abs(r3)
        direct[3] = (r3, e3)

    out = []
    for order in (degree, degree - 1):
        if order == 0:
            out.append(_cdf(x))
            continue
        (series_value, series_error), (direct_value, direct_error) = series[order], direct[order]
        value = jnp.where(use_direct, direct_value, series_value)
        if order % 2 == 0:
            value = jnp.where(flip, -value, value)
        out.append(
            (value, jnp.where(use_direct, source._K_GELU_DIRECT * direct_error, series_error))
        )
    return out[0], out[1]


def _gelu_ratio(x0: jax_NDArray, x: jax_NDArray, degree: int) -> Interval:
    """Outward bound for x0*R_Phi,d + R_Phi,d-1, d = 1, 2, 3."""
    (top, top_error), (below, below_error) = _cdf_ratios(x0, x, degree)
    p = x0 * top
    value = p + below
    pad = (
        jnp.abs(x0) * top_error
        + below_error
        + source._K_GELU_COMBINE * jnp.finfo(x0.dtype).eps * (jnp.abs(p) + jnp.abs(below))
        + _guard(x0.dtype)
    )
    return Interval(value - pad, value + pad)


def gelu_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    return _gelu_ratio(x0, x, 1)


def gelu_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    return _gelu_ratio(x0, x, 2)


def gelu_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    return _gelu_ratio(x0, x, 3)


def gelu_linear_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Secant hull with slope extrema at +/-sqrt(2), including the center."""
    return _linear_coefficient_bounds(
        _gelu_ratio,
        x0,
        lower,
        upper,
        source._GELU_A,
        source._GELU_SLOPE_PEAK,
        source._GELU_SLOPE_TROUGH,
    )


_HESSIAN_TURNS = (
    (-source._GELU_B, source._GELU_HESSIAN_TROUGH),
    (0.0, source._GELU_HESSIAN_PEAK),
    (source._GELU_B, source._GELU_HESSIAN_TROUGH),
)
_CUBIC_TURNS = (
    (-source._GELU_C2, -source._GELU_CUBIC_C2),
    (-source._GELU_C1, source._GELU_CUBIC_C1),
    (source._GELU_C1, -source._GELU_CUBIC_C1),
    (source._GELU_C2, source._GELU_CUBIC_C2),
)


def gelu_coefficient_bounds(x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray) -> Interval:
    """Symmetric rule on [-2, 2]; endpoint/derivative-range rule elsewhere."""
    # The window edge 2 is exact in both dtypes, so the closed window is used.
    window = (lower >= -source._GELU_B) & (upper <= source._GELU_B)
    left = _gelu_ratio(x0, lower, 2)
    right = _gelu_ratio(x0, upper, 2)
    peak = _gelu_ratio(x0, jnp.clip(-x0, lower, upper), 2)
    outside = _endpoint_or_range(_gelu_ratio, x0, lower, upper, 2, _HESSIAN_TURNS)
    return Interval(
        jnp.where(window, jnp.minimum(left.lower, right.lower), outside.lower),
        jnp.where(window, peak.upper, outside.upper),
    )


def gelu_cubic_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """Endpoint or derivative-range rule; assumes endpoints containing x0."""
    return _endpoint_or_range(_gelu_ratio, x0, lower, upper, 3, _CUBIC_TURNS)


def _native(x: jax_NDArray) -> jax_NDArray:
    return jax.nn.gelu(x, approximate=False)


gelu_derivative_range = functools.partial(
    derivative_range_from_ratios,
    linear_ratio=gelu_linear_ratio_bounds,
    turns=((-source._GELU_A, source._GELU_SLOPE_TROUGH), (source._GELU_A, source._GELU_SLOPE_PEAK)),
)


_validate = functools.partial(_scalar.validate, "gelu")
_assemble = functools.partial(_scalar.assemble, _native)


def _enclosure(
    degree: int,
    coefficient_bounds: Callable[[jax_NDArray, jax_NDArray, jax_NDArray], Interval],
    center: jax_NDArray,
    region: IntervalRep,
) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = coefficient_bounds(center, lower, upper)
    return _assemble(center, region, degree, bounds.lower, bounds.upper)


degree1 = functools.partial(_enclosure, 1, gelu_linear_coefficient_bounds)
degree2 = functools.partial(_enclosure, 2, gelu_coefficient_bounds)
degree3 = functools.partial(_enclosure, 3, gelu_cubic_coefficient_bounds)

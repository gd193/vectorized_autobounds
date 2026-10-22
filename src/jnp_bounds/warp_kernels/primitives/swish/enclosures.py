"""Swish scalar device functions; numerics mirror ``jax_enclosures.primitives.swish.enclosures``.

R_swish,d(x0, x) = x0*R_sigmoid,d(x0, x) + R_sigmoid,d-1(x0, x), from the
sigmoid ratio functions, with R_sigmoid,0(x0, x) = sigmoid(x). Turning points,
their values and padding come from ``primitive_constants.swish``. Real branches
replace the JAX selects. Fixed coefficients repeat the native JAX JVP chain of
x*sigmoid(x) with XLA's GPU rounding (``common.native_jax``).
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import swish as source
from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.scalar_enclosures import (
    enclosure_from,
    numpy_dtype,
    slope_extrema_function,
    stored_neighbors,
    turning_point_range_function,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.primitives.sigmoid.enclosures import (
    sigmoid_native_coefficients,
    sigmoid_ratio_function,
)


@cache
def _sigmoid_value_function(dtype: type) -> wp.Function:
    """ratio(c, x) -> vec2 for R_sigmoid,0 = sigmoid(x), from exp(-|x|)."""
    info = np.finfo(numpy_dtype(dtype))
    k, tiny = float(source._K_SWISH_SIGMOID * info.eps), float(8 * info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(x0: dtype, x: dtype) -> interval:
        e = wp.exp(-wp.abs(x))
        s = e / (dtype(1) + e)
        if x >= dtype(0):
            s = dtype(1) / (dtype(1) + e)
        pad = dtype(wp.static(k)) * s + dtype(wp.static(tiny))
        return interval(s - pad, s + pad)

    return ratio


@cache
def swish_ratio_function(dtype: type, degree: int = 2) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d swish remainder ratio."""
    if degree not in (1, 2, 3):
        raise ValueError("Warp swish ratios support degrees 1, 2, 3")
    top = sigmoid_ratio_function(dtype, degree)
    below = (
        _sigmoid_value_function(dtype) if degree == 1 else sigmoid_ratio_function(dtype, degree - 1)
    )
    info = np.finfo(numpy_dtype(dtype))
    k, tiny = float(source._K_SWISH_COMBINE * info.eps), float(8 * info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def ratio(x0: dtype, x: dtype) -> interval:
        t = top(x0, x)
        b = below(x0, x)
        p = x0 * t[0]
        q = x0 * t[1]
        scale = wp.max(wp.abs(p), wp.abs(q)) + wp.max(wp.abs(b[0]), wp.abs(b[1]))
        pad = dtype(wp.static(k)) * scale + dtype(wp.static(tiny))
        return interval(wp.min(p, q) + b[0] - pad, wp.max(p, q) + b[1] + pad)

    return ratio


@cache
def swish_coefficient_function(dtype: type, degree: int) -> wp.Function:
    """top(c, lower, upper) -> vec2: the JAX swish*_coefficient_bounds rule."""
    ratio = swish_ratio_function(dtype, degree)
    if degree == 1:
        return slope_extrema_function(
            dtype,
            ratio,
            source._SWISH_A,
            source._SWISH_SLOPE_PEAK,
            source._SWISH_SLOPE_TROUGH,
        )
    if degree == 2:
        inner, _ = stored_neighbors(source._SWISH_B, dtype)
        return turning_point_range_function(
            dtype,
            ratio,
            (
                (-source._SWISH_B, source._SWISH_HESSIAN_TROUGH),
                (0.0, source._SWISH_HESSIAN_PEAK),
                (source._SWISH_B, source._SWISH_HESSIAN_TROUGH),
            ),
            symmetric_window=inner,
        )
    if degree != 3:
        raise ValueError("Warp swish enclosures support degrees 1, 2, 3")
    return turning_point_range_function(
        dtype,
        ratio,
        (
            (-source._SWISH_C2, -source._SWISH_CUBIC_C2),
            (-source._SWISH_C1, source._SWISH_CUBIC_C1),
            (source._SWISH_C1, -source._SWISH_CUBIC_C1),
            (source._SWISH_C2, source._SWISH_CUBIC_C2),
        ),
    )


@cache
def swish_native_coefficients(dtype: type) -> wp.Function:
    """(p0, p1, p2) = native JAX silu, its JVP and half its second JVP at c.

    silu(x) = x*s(x). JAX's product rule adds xdot*y + x*ydot in that order and
    the logistic JVP is s*(1 - s), so with s' = s*(1 - s) and
    s'' = s'*(1 - s) + s*(-s'): p1 = s + c*s' and 2*p2 = s' + (s' + c*s'').
    """
    mul, add, _, _ = native_jax(dtype)
    sigmoid = sigmoid_native_coefficients(dtype)

    @wp.func
    def coefficients(c: dtype):
        s, d, _ = sigmoid(c)
        q = dtype(1) - s
        dd = add(mul(d, q), mul(s, -d))
        return mul(c, s), add(s, mul(c, d)), mul(add(d, add(d, mul(c, dd))), dtype(0.5))

    return coefficients


@cache
def swish_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``."""
    top = swish_coefficient_function(dtype, degree)
    return enclosure_from(dtype, degree, swish_native_coefficients(dtype), top)

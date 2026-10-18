"""Sigmoid scalar device functions: tanh at halved arguments, as in JAX.

sigmoid(x) = (1 + tanh(x/2))/2 gives R_sigmoid(x0, x) = R_tanh(x0/2, x/2) /
2**(d+1); see ``jax_enclosures.primitives.sigmoid.enclosures``. Fixed coefficients repeat
native JAX: s = 1/(1 + exp(-c)), s*(1 - s), and the product rule.
"""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.warp_kernels.common.native_jax import native_jax
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types
from jnp_bounds.warp_kernels.primitives.tanh.enclosures import (
    enclosure_from,
    tanh_coefficient_function,
    tanh_ratio_function,
)


def _scaled(dtype: type, degree: int, tanh_function: wp.Function, arity: int) -> wp.Function:
    tiny = float(np.finfo(np.float32 if dtype == wp.float32 else np.float64).tiny)
    factor = float(2 ** (degree + 1))
    interval = dtype_to_vec2_map[dtype]

    if arity == 2:

        @wp.func
        def scaled(c: dtype, x: dtype) -> interval:
            r = tanh_function(c / dtype(2), x / dtype(2))
            return interval(r[0] / dtype(factor) - dtype(tiny), r[1] / dtype(factor) + dtype(tiny))

    else:

        @wp.func
        def scaled(c: dtype, lo: dtype, hi: dtype) -> interval:
            r = tanh_function(c / dtype(2), lo / dtype(2), hi / dtype(2))
            return interval(r[0] / dtype(factor) - dtype(tiny), r[1] / dtype(factor) + dtype(tiny))

    return scaled


@cache
def sigmoid_ratio_function(dtype: type, degree: int = 2) -> wp.Function:
    """ratio(c, x) -> vec2: outward bound for the degree-d sigmoid remainder ratio."""
    return _scaled(dtype, degree, tanh_ratio_function(dtype, degree), 2)


def sigmoid_linear_ratio_function(dtype: type) -> wp.Function:
    return sigmoid_ratio_function(dtype, 1)


def sigmoid_cubic_ratio_function(dtype: type) -> wp.Function:
    return sigmoid_ratio_function(dtype, 3)


@cache
def sigmoid_native_coefficients(dtype: type) -> wp.Function:
    """(p0, p1, p2) = native JAX sigmoid, its JVP and half its second JVP at c."""
    mul, add, div, _ = native_jax(dtype)

    @wp.func
    def coefficients(c: dtype):
        s = div(dtype(1), dtype(1) + wp.exp(-c))
        q = dtype(1) - s
        p1 = mul(s, q)
        return s, p1, mul(add(mul(p1, q), mul(s, -p1)), dtype(0.5))

    return coefficients


@cache
def sigmoid_enclosure_function(dtype: type, degree: int) -> wp.Function:
    """enclose(c, lo, hi) -> degree struct from ``get_enclosure_types(dtype)``."""
    top = _scaled(dtype, degree, tanh_coefficient_function(dtype, degree), 3)
    enclosure = get_enclosure_types(dtype)[degree - 1]
    return enclosure_from(dtype, degree, sigmoid_native_coefficients(dtype), top, enclosure)

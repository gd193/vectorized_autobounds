"""Degree-1 Softplus primitive enclosure."""

from functools import cache

import numpy as np
import warp as wp

from jnp_bounds.primitive_constants import softplus as source
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types

from .numerics import softplus_secant_function


@cache
def softplus_linear_ratio_function(dtype: type) -> wp.Function:
    secant = softplus_secant_function(dtype)
    info = np.finfo(np.float32 if dtype == wp.float32 else np.float64)
    eps, tiny = float(info.eps), float(info.tiny)
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def linear(c: dtype, x: dtype) -> interval:
        value = secant(c, x)
        pad = dtype(wp.static(source._K_LINEAR * eps)) * wp.abs(value) + dtype(wp.static(8 * tiny))
        return interval(wp.max(dtype(0), value - pad), wp.min(dtype(1), value + pad))

    return linear


@cache
def softplus_linear_functions(dtype: type) -> tuple:
    linear = softplus_linear_ratio_function(dtype)
    log1p, _ = transcendentals(dtype)
    enclosure = get_enclosure_types(dtype)[0]

    @wp.func
    def enclose(c: dtype, lo: dtype, hi: dtype) -> enclosure:
        e = wp.exp(-wp.abs(c))
        p0 = wp.max(c, dtype(0)) + log1p(e)
        left, right = linear(c, lo), linear(c, hi)
        return enclosure(p0, left[0], right[1])

    return enclose, softplus_secant_function(dtype)

"""Unpadded register-local tanh ratio terms shared with sigmoid composition."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.tanh import _series
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import horner_function
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals


@cache
def series_terms_function(dtype):
    series = horner_function(dtype, _series(numpy_dtype(dtype)))

    @wp.func(inline=True)
    def terms(t: dtype):
        p = series(t * t)
        a = t * p
        return p, a, dtype(1) + t * a

    return terms


@cache
def change_parts_function(dtype):
    _, expm1 = transcendentals(dtype)

    @wp.func(inline=True)
    def parts(center: dtype, endpoint: dtype, t: dtype, center_exp: dtype):
        endpoint_exp = wp.exp(dtype(-2) * wp.abs(endpoint))
        same_tail = (center <= dtype(0)) == (endpoint <= dtype(0))
        weight = wp.where(same_tail, wp.max(center_exp, endpoint_exp), dtype(1))
        numerator = wp.copysign(-expm1(dtype(-2) * wp.abs(t)), t)
        return numerator, weight, (dtype(1) + endpoint_exp) * (dtype(1) + center_exp)

    return parts

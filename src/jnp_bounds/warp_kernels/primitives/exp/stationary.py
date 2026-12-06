"""Register-local sharp scalar quadratic composition for exp."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.exp import _EXP_T_SERIES, _series
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add, horner_function
from jnp_bounds.warp_kernels.composition.sharp import transfer_function
from jnp_bounds.warp_kernels.composition.sharp_roots import extrema_function


@cache
def stationary(dtype, dim):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    series2 = horner_function(dtype, _series(2, numpy_dtype(dtype)))
    series3 = horner_function(dtype, _series(3, numpy_dtype(dtype)))

    @wp.func
    def center(c: dtype) -> dtype:
        return c

    @wp.func
    def factors(d: dtype):
        if wp.abs(d) <= dtype(_EXP_T_SERIES):
            b = series2(d)
            return b, fma(dtype(-2), series3(d), b)
        scale = wp.exp(-wp.abs(d))
        my, mc = wp.where(d > dtype(0), dtype(1), scale), wp.where(d > dtype(0), scale, dtype(1))
        inverse = divide(dtype(1), d)
        g = (dtype(1) - scale) * wp.abs(inverse)
        b = (g - mc) * inverse
        twice_inv = dtype(2) * inverse
        bp = (fma(my, dtype(1) - twice_inv, mc * (dtype(1) + twice_inv)) * inverse) * inverse
        return b, bp

    @wp.func
    def ratio(c: dtype, d: dtype, y: dtype) -> dtype:
        b, _ = factors(d)
        scale = wp.exp(dtype(0.5) * wp.where(d > dtype(_EXP_T_SERIES), y, c))
        return (scale * b) * scale

    @wp.func
    def linear(c: dtype, a: dtype) -> dtype:
        return wp.exp(c) * a

    @wp.func
    def residual(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
        h = fma(a, t, g)
        b, bp = factors(t * h)
        return h * fma(h * fma(a, t, h), bp, dtype(2) * a * b)

    @wp.func
    def prime(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
        h = fma(a, t, g)
        d = t * h
        backward, _ = factors(-d)
        # Scale N'/t² by exp(q) or exp(c), whichever factors(-d) uses.
        weight = dtype(1)
        if d < -dtype(_EXP_T_SERIES):
            weight = wp.exp(d)
        return fma(a * fma(dtype(4) * a, t, dtype(3) * g), weight, (g * h) * h * backward)

    @wp.func
    def curvature(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype):
        # r=1, so L(q)=-6a is linear in the argument displacement.
        cut = hi
        if a < dtype(0):
            level = divide(fma(-g, g, dtype(-6) * a), dtype(4) * a)
            if lo < level and level < hi:
                cut = level
        return cut

    @wp.func
    def derivatives(c: dtype, lo: dtype, hi: dtype):
        bound = wp.exp(wp.max(c, wp.max(lo, hi)))
        return bound, bound, bound

    extrema = extrema_function(dtype, dtype, center, linear, ratio, residual, prime, curvature, derivatives)
    return transfer_function(dtype, dim, linear, ratio, extrema)

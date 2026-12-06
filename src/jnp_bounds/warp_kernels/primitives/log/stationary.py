"""Register-local sharp scalar quadratic composition for log."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.log import _LOG_T_HIGH, _LOG_T_LOW
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.sharp import transfer_function
from jnp_bounds.warp_kernels.composition.sharp_roots import extrema_function

from .enclosures import atanh_series_function


@cache
def stationary(dtype, dim):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    series = atanh_series_function(dtype, 3)

    @wp.func
    def center(c: dtype) -> dtype:
        return c

    @wp.func(inline=True)
    def factors(c: dtype, delta: dtype, y: dtype):
        x = divide(delta, c)
        inverse_argument = divide(c, y)
        if dtype(_LOG_T_LOW) <= x and x <= dtype(_LOG_T_HIGH):
            m, tail = series(x)
            # L'_2(x) = 1/(1+x) - 2*L_3(x), and L_3 = m/2 + tail.
            return fma(x, tail, -m), fma(dtype(-2), tail, inverse_argument - m)
        b = divide(divide(wp.log(divide(y, c)), x) - dtype(1), x)
        return b, divide(fma(dtype(-2), b, -inverse_argument), x)

    @wp.func
    def linear(c: dtype, a: dtype) -> dtype:
        return divide(a, c)

    @wp.func
    def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
        b, _ = factors(c, delta, y)
        return divide(divide(b, c), c)

    @wp.func
    def residual(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
        h = fma(a, t, g)
        b, bp = factors(c, t * h, fma(t, h, c))
        return h * fma(divide(h, c) * fma(a, t, h), bp, dtype(2) * a * b)

    @wp.func
    def prime(state: dtype, c: dtype, g: dtype, a: dtype, t: dtype) -> dtype:
        h = fma(a, t, g)
        # q² N'/t². The reverse second remainder ratio of f' = 1/y is 1/(q² c).
        return fma(g * h, divide(h, c), -a * fma(dtype(4) * a, t, dtype(3) * g))

    @wp.func
    def curvature(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype):
        # L(q)=3a*q gives the eligible argument displacement 3c-g²/a.
        if a > dtype(0):
            cut = fma(-g, divide(g, a), dtype(3) * c)
            if lo < cut and cut < hi:
                return cut
        return hi

    @wp.func
    def derivatives(c: dtype, lo: dtype, hi: dtype):
        # |log^(k)(y)| = (k-1)!/y**k, largest at the smallest argument.
        inverse = divide(dtype(1), wp.min(c, wp.min(lo, hi)))
        squared = inverse * inverse
        return squared, dtype(2) * squared * inverse, dtype(6) * squared * squared

    @wp.func
    def domain(c: dtype, yl: dtype, yu: dtype):
        return yl > dtype(0)

    extrema = extrema_function(dtype, dtype, center, linear, ratio, residual, prime, curvature, derivatives)
    return transfer_function(dtype, dim, linear, ratio, extrema, domain=domain)

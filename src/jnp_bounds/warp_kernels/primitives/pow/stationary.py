"""Register-local sharp quadratic composition for reciprocal."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.sharp import transfer_function


@cache
def stationary(dtype, dim, **params):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    cuts_type = wp.types.vector(length=4, dtype=dtype)

    @wp.func
    def linear(c: dtype, a: dtype) -> dtype:
        return divide(divide(-a, c), c)

    @wp.func
    def ratio(c: dtype, delta: dtype, y: dtype) -> dtype:
        return divide(divide(divide(dtype(1), c), c), y)

    @wp.func
    def domain(c: dtype, yl: dtype, yu: dtype):
        return yl > dtype(0) or yu < dtype(0)

    @wp.func
    def branch(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype, yl: dtype, yu: dtype, upper: bool):
        identity = wp.where(upper, dtype(-wp.inf), dtype(wp.inf))
        bound = identity
        if a != dtype(0):
            first = divide(-g, a)
            if first != dtype(0) and lo <= first and first <= hi and yl <= c and c <= yu:
                bound = linear(c, a)
            if g != dtype(0):
                # R'(t) has numerator (at+s)(2ca-s²-sat). At the second
                # root the coefficient is a*s²/(c²*(4ac-s²)).
                ac2 = (dtype(2) * a) * c
                s2 = g * g
                second = divide(divide(ac2 - s2, g), a)
                y = fma(second, fma(a, second, g), c)
                if second != dtype(0) and lo <= second and second <= hi and yl <= y and y <= yu:
                    v = divide(divide(a, c), c) * divide(s2, dtype(2) * ac2 - s2)
                    bound = wp.where(upper, wp.max(bound, v), wp.min(bound, v))
        return bound

    @wp.func
    def extrema(
        c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
        yl: dtype, yu: dtype, clip: bool, upper_cuts: cuts_type,
    ):
        lower = branch(c, g, au, lo, hi, yl, yu, False)
        upper = branch(c, g, al, lo, hi, yl, yu, True)
        return lower, upper, c

    return transfer_function(dtype, dim, linear, ratio, extrema, domain=domain, increasing=False)

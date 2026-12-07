"""Register-local sharp scalar quadratic composition for exp."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants._exact import coth_series
from jnp_bounds.primitive_constants.exp import _EXP_T_SERIES, _series
from jnp_bounds.warp_kernels.common.interval_arithmetic import upper_fma_function
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add, horner_function
from jnp_bounds.warp_kernels.composition.sharp import bisection_function, transfer_function


@cache
def stationary(dtype, dim):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    upper_fma = upper_fma_function(dtype)
    series2 = horner_function(dtype, _series(2, numpy_dtype(dtype)))
    coth = horner_function(dtype, coth_series(single=dtype == wp.float32))
    cuts_type = wp.types.vector(length=4, dtype=dtype)
    branch_type = wp.types.vector(length=2, dtype=dtype)

    @wp.func
    def ratio(c: dtype, d: dtype, y: dtype) -> dtype:
        b = dtype(0)
        anchor = c
        if wp.abs(d) <= dtype(_EXP_T_SERIES):
            b = series2(d)
        else:
            decay = wp.exp(-wp.abs(d))
            center_weight = wp.where(d > dtype(0), decay, dtype(1))
            inverse = divide(dtype(1), d)
            secant = (dtype(1) - decay) * wp.abs(inverse)
            b = (secant - center_weight) * inverse
            anchor = wp.max(c, y)
        scale = wp.exp(dtype(0.5) * anchor)
        return (scale * b) * scale

    @wp.func
    def linear(c: dtype, a: dtype) -> dtype:
        return wp.exp(c) * a

    @wp.func
    def sign(branch: branch_type, t: dtype) -> dtype:
        g, a = branch[0], branch[1]
        h = fma(a, t, g)
        d = t * h
        if wp.abs(d) <= dtype(2):
            # N/exp(c)=(exp(d)-1)*t²*(a+2*h²*C(d)), with C(d)
            # = ((d/2)coth(d/2)-1)/d². Cancel the removable zero.
            return fma(dtype(2) * h, h * coth(d * d), a)
        # Scale N by exp(-max(c,c+d)) and remove the sign of t³
        # on this arm, where h>0 and sign(t)=sign(d).
        at_y = fma(t, fma(a, t, h), dtype(-2))
        at_c = fma(t, g, dtype(2))
        decay = wp.exp(-wp.abs(d))
        return wp.where(d > dtype(0), fma(at_c, decay, at_y), -fma(at_y, decay, at_c))

    bisect = bisection_function(dtype, branch_type, sign)

    @wp.func(inline=True)
    def extrema(
        c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
        yl: dtype, yu: dtype, clip: bool, lower_cuts: cuts_type, upper_cuts: cuts_type,
    ):
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        # R = exp(c)*a + h²*ratio, h = g+a*t, ratio > 0. Its minimum
        # at h=0 is feasible whenever t=-g/a lies in the box (y=c).
        if al != dtype(0) and g != dtype(0):
            minimum = divide(-g, al)
            if lo <= minimum and minimum <= hi:
                lower = linear(c, al)

        # For F=exp(c+g*t+a*t²), N=t³R' satisfies N''=t*F''' and
        # F'''=F*q'*(q'²+6a). Counting zeros with multiplicity, Rolle
        # bounds the number of zeros of R' by those of F''' (N has a
        # triple zero at 0). For a>0, h=0 exhausts this count. For a<0
        # and reflected g>0, R' is positive at both infinities, negative
        # at the vertex, and has a simple zero at h=0 beyond it.
        # Thus exactly one maximum lies before the vertex (at most three
        # zeros in total, and their total multiplicity must be even).
        # For g=0 the quotient is the exponential secant in t²,
        # monotone in t² by convexity.
        if au < dtype(0) and g != dtype(0):
            l = wp.where(g > dtype(0), lo, -hi)
            u = wp.where(g > dtype(0), hi, -lo)
            slope = wp.abs(g)
            u = wp.min(u, divide(dtype(-0.5) * slope, au))
            if clip:
                reflect = wp.copysign(dtype(1), g)
                if l * fma(au, l, slope) < yl - c:
                    l = reflect * upper_cuts[0]
                if u * fma(au, u, slope) > yu - c:
                    u = reflect * upper_cuts[2]
            branch = branch_type(slope, au)
            if l < u:
                fl, fu = sign(branch, l), sign(branch, u)
                if fl >= dtype(0) and fu <= dtype(0):
                    if fl == dtype(0):
                        u = l
                    elif fu == dtype(0):
                        l = u
                    else:
                        l, u = bisect(branch, l, u, True)
                    t = dtype(0.5) * l + dtype(0.5) * u
                    h = fma(au, t, slope)
                    d = t * h
                    if wp.abs(d) <= dtype(4):
                        # E2(d)=(2*E2(d/2)+E1(d/2)²)/4. Two doublings
                        # keep the Taylor evaluation at |d/4| <= 1.
                        x = dtype(0.25) * d
                        b = series2(x)
                        for i in range(2):
                            e1 = fma(x, b, dtype(1))
                            b = fma(dtype(0.25) * e1, e1, dtype(0.5) * b)
                            x = dtype(2) * x
                        square = upper_fma(h, h, dtype(0))
                        upper = upper_fma(wp.exp(c), upper_fma(square, b, au), dtype(0))
                    else:
                        decay = wp.exp(-wp.abs(d))
                        weight = wp.where(d > dtype(0), decay, dtype(1))
                        gt = slope * t
                        change = wp.copysign(dtype(1) - decay, d)
                        remainder = fma(-weight, gt, change) - weight * fma(slope, t, -gt)
                        scale = wp.exp(dtype(0.5) * wp.max(c, fma(t, h, c)))
                        upper = divide(remainder * scale, t) * divide(scale, t)
                    # On the increasing arm the largest argument is at u.
                    # Bound half |R''| times the squared bracket radius.
                    radius = wp.max(t - l, u - t)
                    h = fma(au, l, slope)
                    da, dh = -au * radius, h * radius
                    db = fma(dtype(2) * au, l, slope) * radius
                    bound = wp.exp(wp.max(c, fma(u, fma(au, u, slope), c)))
                    error = dtype(0.5) * da * da + ((dtype(2) * da * db + da * dh) * h) * dtype(1.0 / 6.0)
                    error += (h * db) * (h * db) * dtype(1.0 / 24.0)
                    upper = fma(bound, error, upper)
        return lower, upper, c

    return transfer_function(dtype, dim, linear, ratio, extrema)

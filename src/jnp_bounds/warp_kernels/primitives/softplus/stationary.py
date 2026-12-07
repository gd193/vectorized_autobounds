"""Sharp scalar quadratic transfer for softplus (Direct isolation for softplus)."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.composition.sharp import bisection_function, transfer_function

from .numerics import _softplus_quadratic_core


@cache
def stationary(dtype, dim):
    if dim != 1 or dtype not in (wp.float32, wp.float64):
        raise ValueError("Sharp Softplus requires one-dimensional float32 or float64 quadratics")
    single = dtype == wp.float32
    divide = fast_divide_f32 if single else wp.div
    # The first omitted term of b' scales as d**6. The smaller float64
    # cutoff keeps the same eighth-derivative expansion below roundoff.
    series_cutoff = 0.125 if single else 1.0 / 256
    cuts_type = wp.types.vector(length=4, dtype=dtype)
    state_type = wp.types.vector(length=3, dtype=dtype)
    log1p, _ = transcendentals(dtype)
    fma = fused_multiply_add(dtype)
    scalar_ratio = _softplus_quadratic_core(dtype, fast_division=single)

    @wp.struct
    class Branch:
        c: dtype
        g: dtype
        a: dtype
        e: dtype

    @wp.func
    def stationary_sign(p: Branch, t: dtype) -> dtype:
        """A sign-equivalent residual for R' on the maximum's arm."""
        h = fma(p.a, t, p.g)
        q_prime = fma(p.a, t, h)
        reflect = wp.where(p.c > dtype(0), dtype(-1), dtype(1))
        d = t * (reflect * h)
        inv_c = divide(dtype(1), dtype(1) + p.e)
        if wp.abs(d) <= dtype(wp.static(series_cutoff)):
            # Taylor-expand b and b' through the eighth derivative at the
            # reflected center. Cancel the common positive S''(c) before
            # evaluating H, so even the deep tail preserves the sign.
            k = (p.e * inv_c) * inv_c
            skew = (dtype(1) - p.e) * inv_c
            p4 = fma(dtype(-6), k, dtype(1))
            p5 = skew * fma(dtype(-12), k, dtype(1))
            p6 = fma(k, fma(dtype(120), k, dtype(-30)), dtype(1))
            p7 = skew * fma(k, fma(dtype(360), k, dtype(-60)), dtype(1))
            p8 = fma(k, fma(k, fma(dtype(-5040), k, dtype(1680)), dtype(-126)), dtype(1))
            b = fma(d, divide(p8, dtype(40320)), divide(p7, dtype(5040)))
            b = fma(d, b, divide(p6, dtype(720)))
            b = fma(d, b, divide(p5, dtype(120)))
            b = fma(d, b, divide(p4, dtype(24)))
            b = fma(d, b, divide(skew, dtype(6)))
            b = fma(d, b, dtype(0.5))
            db = fma(d, divide(p8, dtype(6720)), divide(p7, dtype(1008)))
            db = fma(d, db, divide(p6, dtype(180)))
            db = fma(d, db, divide(p5, dtype(40)))
            db = fma(d, db, divide(p4, dtype(12)))
            db = fma(d, db, divide(skew, dtype(6)))
            H = fma(h * (reflect * db), q_prime, p.a * (dtype(2) * b))
            return wp.copysign(dtype(1), h) * H

        # After canceling the linear tails, multiply the residual t²*R'
        # by |t|*(1+e). Both factors are positive outside the center series.
        center = -wp.abs(p.c)
        y = fma(t, reflect * h, center)
        e = wp.exp(-wp.abs(y))
        correction = log1p((e - p.e) * inv_c)
        side = wp.where(y >= dtype(0), -reflect, reflect)
        base_slope = wp.where(y >= dtype(0), inv_c, p.e * inv_c)
        increment = wp.where(y >= dtype(0), center + correction, correction)
        one_plus_e = dtype(1) + e
        slope = fma(q_prime, e, (one_plus_e * base_slope) * p.g)
        return wp.copysign(dtype(1), t) * fma(side * t, slope, -dtype(2) * one_plus_e * increment)

    bisect = bisection_function(dtype, Branch, stationary_sign)

    @wp.func
    def maximum(p: Branch, lo: dtype, hi: dtype, yl: dtype, yu: dtype, clip: bool, cuts: cuts_type):
        # The other arm contains the minimum (-g/a). H is nonzero at
        # the vertex and minimum with the same sign at both. The common
        # sign of R' at both tails puts the sole maximum on this arm.
        vertex = divide(-dtype(0.5) * p.g, p.a)
        if (p.g > dtype(0)) == (p.a > dtype(0)):
            lo = wp.max(lo, vertex)
        else:
            hi = wp.min(hi, vertex)
        if clip:
            lower, upper = yl, yu
            if p.g < dtype(0):
                lower, upper = yu, yl
            d0, d1 = lower - p.c, upper - p.c
            if wp.abs(lo * fma(p.a, lo, p.g)) > wp.abs(d0):
                lo = wp.max(lo, wp.where(p.g < dtype(0), cuts[2], cuts[0]))
            if wp.abs(hi * fma(p.a, hi, p.g)) > wp.abs(d1):
                hi = wp.min(hi, wp.where(p.g < dtype(0), cuts[0], cuts[2]))
        t = dtype(wp.inf)
        error = dtype(0)
        # On this arm q' has a fixed sign. If |q'|² <= 6|a| everywhere,
        # phi''' has a fixed sign, as does its integral R'.
        twice_a = dtype(2) * p.a
        bmax = wp.max(wp.abs(fma(twice_a, lo, p.g)), wp.abs(fma(twice_a, hi, p.g)))
        if lo < hi and bmax * bmax > dtype(6) * wp.abs(p.a):
            fl = stationary_sign(p, lo)
            fr = stationary_sign(p, hi)
            if fl > dtype(0) and fr < dtype(0):
                l, u = bisect(p, lo, hi, True)
                t = dtype(0.5) * l + dtype(0.5) * u
                # At the root R' = 0. Taylor's theorem bounds the loss by
                # half the supremum of |R''| times the squared distance to
                # the farther bracket endpoint. For h = g+a*t, q' = h+a*t,
                # R'' = 2*a²*b + (4*a*h*q' + 2*a*h²)*b' + h²*q'²*b''.
                # Integrating the softplus derivative bounds gives
                # |b| <= 1/8, |b'| <= 1/24, |b''| <= 1/48.
                h = wp.max(wp.abs(fma(p.a, l, p.g)), wp.abs(fma(p.a, u, p.g)))
                b = h + wp.abs(p.a) * wp.max(wp.abs(l), wp.abs(u))
                radius = wp.max(t - l, u - t)
                da, dh, db = wp.abs(p.a) * radius, h * radius, b * radius
                error = dtype(0.125) * da * da + (
                    (dtype(2) * da * db + da * dh) * h
                ) * dtype(0.042) + (h * db) * (h * db) * dtype(0.011)
                # In a common tail |S''|, |S'''| and |S''''| are bounded by
                # exp(-distance), replacing the global derivative bound of 1/4.
                distance = wp.max(yl, -yu)
                error *= wp.min(dtype(1), dtype(4) * wp.exp(-distance))
        return t, error

    @wp.func
    def inherited(a: dtype, tail: dtype, reflect: dtype):
        return fma(reflect * a, tail, wp.where(reflect < dtype(0), a, dtype(0)))

    @wp.func
    def linear(state: state_type, a: dtype) -> dtype:
        return inherited(a, state[1], state[0])

    @wp.func
    def ratio(state: state_type, delta: dtype, y: dtype) -> dtype:
        r, _ = scalar_ratio(state[1], state[2], delta * state[0], y * state[0])
        return r

    @wp.func
    def extrema(
        c: dtype,
        g: dtype,
        al: dtype,
        au: dtype,
        lo: dtype,
        hi: dtype,
        yl: dtype,
        yu: dtype,
        clip: bool,
        lower_cuts: cuts_type,
        upper_cuts: cuts_type,
    ):
        e = wp.exp(-wp.abs(c))
        peak, peak_error = dtype(wp.inf), dtype(0)
        if g != dtype(0):
            if au != dtype(0):
                peak, peak_error = maximum(Branch(c, g, au, e), lo, hi, yl, yu, clip, upper_cuts)
            elif yl <= -c and -c <= yu:
                peak = divide(-dtype(2) * c, g)
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        reflect = wp.where(c > dtype(0), dtype(-1), dtype(1))
        state = state_type(reflect, divide(e, dtype(1) + e), log1p(e))
        if g != dtype(0) and al != dtype(0):
            minimum = divide(-g, al)
            if lo <= minimum and minimum <= hi:
                lower = linear(state, al)
        if lo <= peak and peak <= hi:
            h = fma(au, peak, g)
            r = ratio(state, peak * h, fma(peak, h, c))
            upper = fma(r * h, h, linear(state, au)) + peak_error
        return lower, upper, state

    @wp.func
    def cap(g: dtype, au: dtype, upper: dtype) -> dtype:
        # Split off the affine input (S'' <= 1/4) and use the 1-Lipschitz bound
        # on the quadratic increment. This keeps coarse brackets useful.
        return wp.min(upper, fma(dtype(0.125) * g, g, wp.max(au, dtype(0))))

    return transfer_function(dtype, dim, linear, ratio, extrema, cap=cap)

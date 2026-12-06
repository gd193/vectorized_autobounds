"""Sharp scalar quadratic transfer for softplus (Direct isolation for softplus)."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.composition.nodes import layout

from .numerics import _softplus_quadratic_core


@cache
def stationary(dtype, dim):
    if dim != 1 or dtype not in (wp.float32, wp.float64):
        raise ValueError("Sharp Softplus requires one-dimensional float32 or float64 quadratics")
    single = dtype == wp.float32
    divide = fast_divide_f32 if single else wp.div
    # The stationary-value allowance scales as 4**(-steps). Fifteen more
    # halvings compensate for the 29 extra significand bits in float64.
    steps = 16 if single else 31
    # The first omitted term of b' scales as d**6. The smaller float64
    # cutoff keeps the same eighth-derivative expansion below roundoff.
    series_cutoff = 0.125 if single else 1.0 / 256
    cuts_type = wp.types.vector(length=4, dtype=dtype)
    types = layout(dtype, dim, 2)
    prepared, top = types.prepared, types.top
    log1p, _ = transcendentals(dtype)
    fma = fused_multiply_add(dtype)
    ratio = _softplus_quadratic_core(dtype, fast_division=single)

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

        # Substitute b' = ((S'(q)-S'(c))/d - 2*b)/d into H and
        # evaluate t²*R' = q'*(S'(q)-S'(c)) - 2*h*d*b. After
        # canceling the symbolic linear tails this needs one exponential
        # and shares its result between the log increment and the slope.
        # Forming b and b' separately here would repeat that work and lose
        # the cancellation in the positive-tail affine term.
        center = -wp.abs(p.c)
        y = fma(t, reflect * h, center)
        e = wp.exp(-wp.abs(y))
        tail = divide(e, dtype(1) + e)
        correction = log1p((e - p.e) * inv_c)
        if y >= dtype(0):
            return fma(-reflect * p.g, inv_c, fma(
                -reflect * q_prime, tail, -dtype(2) * divide(center + correction, t),
            ))
        return fma(reflect * p.g, p.e * inv_c, fma(
            reflect * q_prime, tail, -dtype(2) * divide(correction, t),
        ))

    @wp.func
    def preimages(g: dtype, a: dtype, delta: dtype) -> top:
        if a == dtype(0):
            if g == dtype(0):
                return top(dtype(wp.inf))
            return top(divide(delta, g), dtype(wp.inf))
        if delta == dtype(0):
            return top(dtype(0), divide(-g, a))
        disc = fma(dtype(4) * a, delta, g * g)
        if disc < dtype(0):
            return top(dtype(wp.inf))
        # The far root uses a sum of like signs. Use the root product for the near root.
        q = dtype(0.5) * (g + wp.copysign(wp.sqrt(disc), g))
        return top(divide(delta, q), divide(-q, a))

    @wp.func
    def clip_cuts(g: dtype, a: dtype, c: dtype, yl: dtype, yu: dtype):
        at_lower = preimages(g, a, yl - c)
        at_upper = preimages(g, a, yu - c)
        return cuts_type(at_lower[0], at_lower[1], at_upper[0], at_upper[1])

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
                l, u = lo, hi
                for _iteration in range(wp.static(steps)):
                    mid = dtype(0.5) * l + dtype(0.5) * u
                    fm = stationary_sign(p, mid)
                    l = wp.where(fm > dtype(0), mid, l)
                    u = wp.where(fm < dtype(0), mid, u)
                t = dtype(0.5) * l + dtype(0.5) * u
                # At the root R' = 0. Taylor's theorem bounds the loss by
                # half the supremum of |R''| times the squared bracket span
                # (also valid with zero halvings). For h = g+a*t, q' = h+a*t,
                # R'' = 2*a²*b + (4*a*h*q' + 2*a*h²)*b' + h²*q'²*b''.
                # Integrating the softplus derivative bounds gives
                # |b| <= 1/8, |b'| <= 1/24, |b''| <= 1/48.
                h = wp.max(wp.abs(fma(p.a, l, p.g)), wp.abs(fma(p.a, u, p.g)))
                b = h + wp.abs(p.a) * wp.max(wp.abs(l), wp.abs(u))
                span = u - l
                da, dh, db = wp.abs(p.a) * span, h * span, b * span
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
    def coefficient(a: dtype, h: dtype, r: dtype, tail: dtype, reflect: dtype):
        return fma(r * h, h, inherited(a, tail, reflect))

    @wp.func
    def candidate_hull(
        p: Branch,
        al: dtype,
        lo: dtype,
        hi: dtype,
        yl: dtype,
        yu: dtype,
        clip: bool,
    ):
        upper_cuts = cuts_type(dtype(wp.inf))
        if clip:
            upper_cuts = clip_cuts(p.g, p.a, p.c, yl, yu)
        peak, peak_error = dtype(wp.inf), dtype(0)
        if p.g != dtype(0):
            if p.a != dtype(0):
                peak, peak_error = maximum(p, lo, hi, yl, yu, clip, upper_cuts)
            elif yl <= -p.c and -p.c <= yu:
                peak = divide(-dtype(2) * p.c, p.g)
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        reflect = wp.where(p.c > dtype(0), dtype(-1), dtype(1))
        tail = divide(p.e, dtype(1) + p.e)
        normalizer = log1p(p.e)
        # Fold the stationary candidates before opening the stream so the
        # root bracket and its allowance die before the lower cuts are live.
        if p.g != dtype(0) and al != dtype(0):
            minimum = divide(-p.g, al)
            if lo <= minimum and minimum <= hi:
                lower = inherited(al, tail, reflect)
        if lo <= peak and peak <= hi:
            h = fma(p.a, peak, p.g)
            y = fma(peak, h * reflect, -wp.abs(p.c))
            r, _ = ratio(tail, normalizer, (peak * h) * reflect, y)
            upper = coefficient(p.a, h, r, tail, reflect) + peak_error

        lower_cuts = cuts_type(dtype(wp.inf))
        if clip:
            lower_cuts = clip_cuts(p.g, al, p.c, yl, yu)
        # Stream the center, box endpoints, clip cuts and stationary points
        # of the constant clip branches. Unroll the slots to keep the
        # preimages in registers and specialize the geometry of each slot.
        for i in range(16):
            if wp.static(i < 6) or clip:
                slot = i // 2
                is_upper = (i & 1) != 0
                a = wp.where(is_upper, p.a, al)
                t = dtype(0)
                level = wp.where(is_upper, yu, yl)
                constant = slot == 7
                active = not constant or p.g != dtype(0)
                cut = slot >= 3 and slot < 7
                low_level = slot < 5
                if slot == 0:
                    # The center limit must be approached through feasible offsets.
                    if clip and lo != hi:
                        if p.g == dtype(0):
                            active = (yl < p.c or p.a >= dtype(0)) and (
                                yu > p.c or al <= dtype(0)
                            )
                            if (is_upper and yu == p.c and a > dtype(0)) or (
                                not is_upper and yl == p.c and a < dtype(0)
                            ):
                                a = dtype(0)
                        else:
                            left_rises = p.g < dtype(0)
                            active = (
                                (lo < dtype(0) and wp.where(left_rises, p.c < yu, p.c > yl))
                                or (hi > dtype(0) and wp.where(left_rises, p.c > yl, p.c < yu))
                            )
                elif slot < 3:
                    t = wp.where(slot == 1, lo, hi)
                    active = t != dtype(0)
                    if clip:
                        dl, du = yl - p.c, yu - p.c
                        ql = t * fma(al, t, p.g)
                        qu = t * fma(p.a, t, p.g)
                        active = active and ql <= du and qu >= dl
                        constant = wp.where(is_upper, qu > du, ql < dl)
                elif cut:
                    cuts = wp.where(is_upper, upper_cuts, lower_cuts)
                    near = (slot & 1) != 0
                    t = wp.where(
                        near, wp.where(low_level, cuts[0], cuts[2]),
                        wp.where(low_level, cuts[1], cuts[3]),
                    )
                    level = wp.where(low_level, yl, yu)
                    active = t != dtype(0)
                if active and lo <= t and t <= hi:
                    h = fma(a, t, p.g)
                    delta = t * h
                    y = fma(t, h * reflect, -wp.abs(p.c))
                    if constant or cut:
                        delta = level - p.c
                        y = level * reflect
                    r, _ = ratio(tail, normalizer, delta * reflect, y)
                    if slot == 7:
                        # The derivative vanishes at 2*(S(level)-S(c))/(S'(c)*g).
                        slope = inherited(dtype(1), tail, reflect)
                        linear = slope * p.g
                        t = divide((dtype(2) * delta) * fma(delta, r, slope), linear)
                        active = (
                            t != dtype(0) and lo <= t and t <= hi
                            and t * fma(al, t, p.g) <= delta
                            and delta <= t * fma(p.a, t, p.g)
                        )
                    if active:
                        if constant or cut:
                            inverse = divide(dtype(1), t)
                            h = delta * inverse
                            if constant:
                                a = (fma(-t, p.g, delta) * inverse) * inverse
                        bound = coefficient(a, h, r, tail, reflect)
                        # At an opposite-branch cut, the admitted value is a singleton.
                        if is_upper or (cut and not low_level):
                            upper = wp.max(upper, bound)
                        if not is_upper or (cut and low_level):
                            lower = wp.min(lower, bound)
        return lower, upper

    @wp.func
    def transfer(p: prepared) -> top:
        c, g = p.r[0], p.r[1]
        lo, hi = p.lo[0], p.hi[0]
        yl, yu = p.U[0], p.U[1]
        al, au = p.a[0], p.a[1]
        if not (al <= au and lo <= dtype(0) and dtype(0) <= hi and yl <= c and c <= yu):
            return top(dtype(wp.nan))
        clip = yl > p.natural_range[0] or yu < p.natural_range[1]
        lower, upper = candidate_hull(Branch(c, g, au, wp.exp(-wp.abs(c))), al, lo, hi, yl, yu, clip)
        # Independently cap the maximum by splitting off the affine input
        # (S'' <= 1/4) and using the 1-Lipschitz bound on the quadratic
        # increment. This keeps coarse brackets useful at large scales.
        upper = wp.min(upper, fma(dtype(0.125) * g, g, wp.max(au, dtype(0))))
        return top(lower, upper)

    return transfer

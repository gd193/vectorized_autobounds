"""Sharp scalar quadratic transfer for softplus (Direct isolation for softplus)."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import upper_fma
from jnp_bounds.warp_kernels.common.scalar_math import (
    fused_multiply_add,
    reciprocal_f32_scaled,
)
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.composition.nodes import layout

from .numerics import _softplus_quadratic_core


_BISECTION_STEPS = 16


@cache
def stationary(dtype, dim):
    if dtype != wp.float32 or dim != 1:
        raise ValueError("Sharp Softplus requires one-dimensional float32 quadratics")
    types = layout(dtype, dim, 2)
    prepared, top = types.prepared, types.top
    log1p, _ = transcendentals(dtype)
    fma = fused_multiply_add(dtype)
    fma64 = fused_multiply_add(wp.float64)
    add_product = upper_fma(dtype)
    ratio = _softplus_quadratic_core(dtype)
    eps = 2.0**-23
    tiny = 2.0**-126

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
        inv_c = dtype(1) / (dtype(1) + p.e)
        if wp.abs(d) <= dtype(0.125):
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
            b = fma(d, p8 / dtype(40320), p7 / dtype(5040))
            b = fma(d, b, p6 / dtype(720))
            b = fma(d, b, p5 / dtype(120))
            b = fma(d, b, p4 / dtype(24))
            b = fma(d, b, skew / dtype(6))
            b = fma(d, b, dtype(0.5))
            db = fma(d, p8 / dtype(6720), p7 / dtype(1008))
            db = fma(d, db, p6 / dtype(180))
            db = fma(d, db, p5 / dtype(40))
            db = fma(d, db, p4 / dtype(12))
            db = fma(d, db, skew / dtype(6))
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
        tail = e / (dtype(1) + e)
        correction = log1p((e - p.e) * inv_c)
        if y >= dtype(0):
            return fma(-reflect * p.g, inv_c, fma(
                -reflect * q_prime, tail, -dtype(2) * ((center + correction) / t),
            ))
        return fma(reflect * p.g, p.e * inv_c, fma(
            reflect * q_prime, tail, -dtype(2) * (correction / t),
        ))

    @wp.func_native("""
        // Keep level-center as a two-term expansion. Halve first only
        // when subtracting the finite inputs would overflow binary32.
        float delta = level - center;
        int shift = 0;
        if (fabsf(delta) > 0x1.fffffep127f) {
            level *= 0.5f;
            center *= 0.5f;
            delta = level - center;
            shift = 1;
        }
        const float z = delta - level;
        const float low = (level - (delta - z)) - (center + z);
        if (delta == 0.0f)
            return wp::vec2f(0.0f, a == 0.0f ? INFINITY : -g / a);

        int ed, eg;
        const float d = frexpf(delta, &ed);
        const float gm = frexpf(g, &eg);
        if (a == 0.0f)
            return wp::vec2f(g != 0.0f ? ldexpf(d / gm, ed + shift - eg) : INFINITY, INFINITY);

        // Compute the discriminant divided by a power of four, so neither
        // product can overflow, and comparable terms cannot underflow.
        int ea;
        const float A = frexpf(a, &ea);
        const int product_exp = ea + ed + shift + 2;
        const int half_exp = (product_exp + 1) >> 1;
        const int e = g != 0.0f && eg > half_exp ? eg : half_exp;
        const float G = ldexpf(gm, eg - e);
        const int de = product_exp - 2 * e;
        const float D = ldexpf(d, de);
        const float ad = A * D;
        const float dl = ldexpf(ldexpf(low, -ed), de);
        const float error = fmaf(A, dl, fmaf(A, D, -ad));
        const float disc = fmaf(G, G, ad) + error;
        if (disc < 0.0f)
            return wp::vec2f(INFINITY);

        // The large numerator uses a sum with equal signs. Recover the
        // near root from the product of the roots.
        const float q = 0.5f * (G + copysignf(sqrtf(disc), g));
        return wp::vec2f(ldexpf(d / q, ed + shift - e), -ldexpf(q / A, e - ea));
    """)
    def preimages(g: dtype, a: dtype, center: dtype, level: dtype) -> wp.vec2f: ...

    @wp.func
    def clip_cuts(g: dtype, a: dtype, c: dtype, yl: dtype, yu: dtype):
        at_lower = preimages(g, a, c, yl)
        at_upper = preimages(g, a, c, yu)
        return wp.vec4f(at_lower[0], at_lower[1], at_upper[0], at_upper[1])

    @wp.func
    def maximum(p: Branch, lo: dtype, hi: dtype, yl: dtype, yu: dtype, clip: bool, cuts: wp.vec4f):
        # The other arm contains the minimum (-g/a). H is nonzero at
        # the vertex and minimum with the same sign at both. The common
        # sign of R' at both tails puts the sole maximum on this arm.
        vertex = (-dtype(0.5) * p.g) / p.a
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
                steps = wp.static(_BISECTION_STEPS)
                for _iteration in range(steps):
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
                # The segment from c to each feasible q lies in [yl, yu].
                # In a common tail all three derivatives are bounded by
                # exp(-distance). Retain the global bound near the origin.
                # A factor of two covers evaluation of the tail cap in float32.
                distance = wp.max(yl, -yu)
                tail_scale = wp.min(dtype(1), wp.max(dtype(tiny), dtype(8) * wp.exp(-distance)))
                error *= tail_scale
        return t, error

    @wp.func
    def inherited_upper(a: dtype, tail: dtype, tail_error: dtype, reflect: dtype):
        if wp.isinf(a):
            return a
        factor = wp.max(dtype(0), tail + wp.copysign(tail_error, reflect * a))
        return add_product(reflect * a, factor, wp.where(reflect < dtype(0), a, dtype(0)))

    @wp.func
    def directed_bound(
        a: dtype, mag: dtype, r: dtype, pad: dtype, tail: dtype,
        tail_error: dtype, reflect: dtype, constant: bool,
        central: bool, upper: bool,
    ):
        a = wp.where(upper, a, -a)
        if constant:
            a = add_product(dtype(wp.static(3 * eps)), wp.abs(a), a)
        inherited = inherited_upper(a, tail, tail_error, reflect)
        r = wp.where(upper, wp.min(dtype(0.125), r + pad), -wp.max(dtype(0), r - pad))
        if central:
            r = wp.where(upper, dtype(0.125), -dtype(0.125))
        return add_product(add_product(r, mag, dtype(0)), mag, inherited)

    @wp.func
    def candidate_ratio(tail: dtype, normalizer: dtype, delta: dtype, y: dtype, cut: bool):
        r, budget = ratio(tail, normalizer, delta, y)
        geometry = wp.where(cut, dtype(8), dtype(4))
        pad = (budget + geometry) * dtype(eps) * wp.abs(r) + dtype(wp.static(8 * tiny))
        return r, pad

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
        upper_cuts = wp.vec4f(wp.inf)
        if clip:
            upper_cuts = clip_cuts(p.g, p.a, p.c, yl, yu)
        peak, peak_error = dtype(wp.inf), dtype(0)
        if p.g != dtype(0):
            if p.a != dtype(0):
                peak, peak_error = maximum(p, lo, hi, yl, yu, clip, upper_cuts)
            elif yl <= -p.c and -p.c <= yu:
                peak = (-dtype(2) * p.c) / p.g
        lower, upper = dtype(-wp.inf), dtype(-wp.inf)
        reflect = wp.where(p.c > dtype(0), dtype(-1), dtype(1))
        tail = p.e / (dtype(1) + p.e)
        tail_error = fma(dtype(wp.static(4 * eps)), tail, dtype(tiny))
        if p.c == dtype(0):
            tail_error = dtype(0)
        normalizer = log1p(p.e)
        # Fold the stationary candidates before opening the stream so the
        # root bracket and its allowance die before the lower cuts are live.
        if p.g != dtype(0) and al != dtype(0):
            minimum = -p.g / al
            if lo <= minimum and minimum <= hi:
                lower = inherited_upper(-al, tail, tail_error, reflect)
        if lo <= peak and peak <= hi:
            h = fma(p.a, peak, p.g)
            y = fma(peak, h * reflect, -wp.abs(p.c))
            r, pad = candidate_ratio(tail, normalizer, (peak * h) * reflect, y, False)
            bound = directed_bound(p.a, wp.abs(h), r, pad, tail, tail_error, reflect, False, False, True)
            upper = add_product(dtype(1), peak_error, bound)
        # Fold the cut points before scanning the center and box endpoints.
        # This lets the register allocator release the roots before the
        # constant-branch coefficient calculation.
        if clip:
            lower_cuts = clip_cuts(p.g, al, p.c, yl, yu)
            for i in range(8):
                is_upper = (i & 4) != 0
                low_level = (i & 2) == 0
                a = wp.where(is_upper, p.a, al)
                cuts = wp.where(is_upper, upper_cuts, lower_cuts)
                if (i & 1) == 0:
                    t = wp.where(low_level, cuts[0], cuts[2])
                else:
                    t = wp.where(low_level, cuts[1], cuts[3])
                if t != dtype(0) and lo <= t and t <= hi:
                    level = wp.where(low_level, yl, yu)
                    cut_delta = wp.float64(level) - wp.float64(p.c)
                    h = dtype(cut_delta * reciprocal_f32_scaled(wp.float64(t)))
                    r, pad = candidate_ratio(tail, normalizer, dtype(cut_delta) * reflect, level * reflect, True)
                    mag = wp.abs(h)
                    # These opposite-branch cuts leave only one admitted value,
                    # so both directed bounds share the same ratio evaluation.
                    if is_upper or not low_level:
                        ru = directed_bound(a, mag, r, pad, tail, tail_error, reflect, False, False, True)
                        upper = wp.max(upper, ru)
                    if not is_upper or low_level:
                        rl = directed_bound(a, mag, r, pad, tail, tail_error, reflect, False, False, False)
                        lower = wp.max(lower, rl)
        for i in range(6):
            is_upper = (i & 1) != 0
            constant, active = False, True
            t = dtype(0)
            a = wp.where(is_upper, p.a, al)
            level = dtype(p.c)
            if i < 2:
                # The center limit must be approached through feasible offsets.
                if clip and lo != hi:
                    if p.g == dtype(0):
                        active = (yl < p.c or p.a >= dtype(0)) and (yu > p.c or al <= dtype(0))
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
            else:
                t = wp.where(i < 4, lo, hi)
                active = t != dtype(0)
                if active and clip:
                    dl, du = yl - p.c, yu - p.c
                    ql = t * fma(al, t, p.g)
                    qu = t * fma(p.a, t, p.g)
                    active = ql <= du and qu >= dl
                    constant = wp.where(is_upper, qu > du, ql < dl)
                    level = wp.where(is_upper, yu, yl)
            if active and lo <= t and t <= hi:
                h = fma(a, t, p.g)
                delta = t * h
                y = fma(t, h * reflect, -wp.abs(p.c))
                if constant:
                    exact_delta = wp.float64(level) - wp.float64(p.c)
                    delta = dtype(exact_delta)
                    z = wp.float64(t)
                    inverse = reciprocal_f32_scaled(z)
                    h = dtype(exact_delta * inverse)
                    y = level * reflect
                    a = dtype((fma64(-z, wp.float64(p.g), exact_delta) * inverse) * inverse)
                r, pad = candidate_ratio(tail, normalizer, delta * reflect, y, False)
                mag = wp.abs(h)
                central = t == dtype(0) and p.c == dtype(0)
                bound = directed_bound(a, mag, r, pad, tail, tail_error, reflect, constant, central, is_upper)
                if is_upper:
                    upper = wp.max(upper, bound)
                else:
                    lower = wp.max(lower, bound)
        return -lower, upper

    @wp.func
    def transfer(p: prepared) -> top:
        c, g = p.r[0], p.r[1]
        lo, hi = p.lo[0], p.hi[0]
        yl, yu = p.U[0], p.U[1]
        al, au = p.a[0], p.a[1]
        if not (wp.isfinite(c) and wp.isfinite(g) and al <= au and
                lo <= dtype(0) and dtype(0) <= hi and yl <= c and c <= yu):
            return top(dtype(wp.nan))
        e = wp.exp(-wp.abs(c))
        if wp.isinf(al) or wp.isinf(au) or wp.isinf(lo) or wp.isinf(hi):
            # Convexity bounds the quotient below by sigma(c)*al.
            # Above, split off the affine input's remainder (S'' <= 1/4)
            # and transport the quadratic term through the 1-Lipschitz map.
            tail = e / (dtype(1) + e)
            tail_error = fma(dtype(wp.static(4 * eps)), tail, dtype(tiny))
            if c == dtype(0):
                tail_error = dtype(0)
            reflect = wp.where(c > dtype(0), dtype(-1), dtype(1))
            return top(
                -inherited_upper(-al, tail, tail_error, reflect),
                add_product(dtype(0.125) * g, g, wp.max(au, dtype(0))),
            )
        if not (wp.isfinite(yl) and wp.isfinite(yu)):
            return top(dtype(wp.nan))
        clip = yl > p.natural_range[0] or yu < p.natural_range[1]
        lower, upper = candidate_hull(Branch(c, g, au, e), al, lo, hi, yl, yu, clip)
        # Independently cap the maximum by splitting off the affine input
        # (S'' <= 1/4) and using the 1-Lipschitz bound on the quadratic
        # increment. This keeps coarse brackets useful at large scales.
        upper = wp.min(upper, add_product(dtype(0.125) * g, g, wp.max(au, dtype(0))))
        if not (wp.isfinite(lower) and wp.isfinite(upper) and lower <= upper):
            return top(dtype(wp.nan))
        return top(lower, upper)

    return transfer

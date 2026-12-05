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
        left = preimages(g, a, c, yl)
        right = preimages(g, a, c, yu)
        return wp.vec4f(left[0], left[1], right[0], right[1])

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
        return t, error

    @wp.func
    def inherited_upper(a: dtype, tail: dtype, tail_error: dtype, reflect: dtype):
        if wp.isinf(a):
            return a
        factor = wp.max(dtype(0), tail + wp.copysign(tail_error, reflect * a))
        return add_product(reflect * a, factor, wp.where(reflect < dtype(0), a, dtype(0)))

    @wp.func
    def endpoint(
        p: Branch,
        other: dtype,
        lo: dtype,
        hi: dtype,
        yl: dtype,
        yu: dtype,
        clip: bool,
        upper: bool,
        peak: dtype,
        peak_error: dtype,
        cuts: wp.vec4f,
        opposite_cuts: wp.vec4f,
    ):
        direction = wp.where(upper, dtype(1), dtype(-1))
        best = dtype(-wp.inf)
        reflect = wp.where(p.c > dtype(0), dtype(-1), dtype(1))
        tail = p.e / (dtype(1) + p.e)
        tail_error = fma(dtype(wp.static(4 * eps)), tail, dtype(tiny))
        if p.c == dtype(0):
            tail_error = dtype(0)
        normalizer = log1p(p.e)
        iterations = wp.where(clip, 10, 4)
        for i in range(iterations):
            a, t = dtype(p.a), dtype(0)
            error = dtype(0)
            level = dtype(p.c)
            constant, at_cut, active = False, False, True
            minimum = False
            if i == 0:
                # At an active central clip, only approach zero through
                # feasible offsets. With g=0 the clipped level has top 0.
                if clip and lo != hi:
                    if p.g == dtype(0):
                        al, au = wp.min(a, other), wp.max(a, other)
                        active = (yl < p.c or au >= dtype(0)) and (yu > p.c or al <= dtype(0))
                        if (upper and yu == p.c and a > dtype(0)) or (
                            not upper and yl == p.c and a < dtype(0)
                        ):
                            a = dtype(0)
                    else:
                        left_rises = p.g < dtype(0)
                        active = (
                            (lo < dtype(0) and wp.where(left_rises, p.c < yu, p.c > yl))
                            or (hi > dtype(0) and wp.where(left_rises, p.c > yl, p.c < yu))
                        )
            elif i < 3:
                t = wp.where(i == 1, lo, hi)
                active = t != dtype(0)
                if active and clip:
                    q = t * fma(a, t, p.g)
                    opposite = t * fma(other, t, p.g)
                    dl, du = yl - p.c, yu - p.c
                    if upper:
                        active = q >= dl and opposite <= du
                        constant, level = q > du, yu
                    else:
                        active = q <= du and opposite >= dl
                        constant, level = q < dl, yl
            elif i == 3:
                if p.g == dtype(0):
                    active = False
                elif not upper and a != dtype(0):
                    t = -p.g / a
                    minimum = True
                elif upper:
                    t, error = peak, peak_error
                else:
                    active = False
            else:
                # A clipped endpoint can change only at intersections of
                # its quadratic with either level, or of the opposite
                # quadratic with the active level. Stream the three pairs.
                # On a constant branch, R'' at a stationary point has the
                # sign of S(level)-S(c). The upper clip gives a minimum,
                # and the lower clip gives a maximum.
                if i < 6:
                    level = yl
                elif i < 8:
                    level = yu
                else:
                    level = wp.where(upper, yu, yl)
                    a = other
                near = (i & 1) == 0
                low_cut = i < 6 or (i >= 8 and not upper)
                selected = cuts
                if i >= 8:
                    selected = opposite_cuts
                if not near:
                    t = wp.where(low_cut, selected[1], selected[3])
                else:
                    t = wp.where(low_cut, selected[0], selected[2])
                active = t != dtype(0)
                at_cut = True
            if active and lo <= t and t <= hi:
                h = wp.where(minimum, dtype(0), fma(a, t, p.g))
                delta = t * h
                if at_cut or constant:
                    exact_delta = wp.float64(level) - wp.float64(p.c)
                    delta = dtype(exact_delta)
                    z = wp.float64(t)
                    inverse = reciprocal_f32_scaled(z)
                    h = dtype(exact_delta * inverse)
                    if constant:
                        a = dtype((fma64(-z, wp.float64(p.g), exact_delta) * inverse) * inverse)
                y = fma(t, h * reflect, -wp.abs(p.c))
                if constant or at_cut:
                    y = level * reflect
                r, budget = ratio(tail, normalizer, delta * reflect, y)
                geometry = wp.where(at_cut, dtype(8), dtype(4))
                pad = (budget + geometry) * dtype(eps) * wp.abs(r) + dtype(wp.static(8 * tiny))
                r = wp.where(upper, wp.min(dtype(0.125), r + pad), -wp.max(dtype(0), r - pad))
                if t == dtype(0) and p.c == dtype(0):
                    r = direction * dtype(0.125)
                # Bound sigma(c)*a in its small tail, where sigmoid remains
                # well-conditioned even when its complement rounds to one.
                a *= direction
                if constant:
                    a = add_product(dtype(wp.static(3 * eps)), wp.abs(a), a)
                inherited = inherited_upper(a, tail, tail_error, reflect)
                mag = wp.abs(h)
                bound = add_product(add_product(r, mag, dtype(0)), mag, inherited)
                best = wp.max(best, add_product(dtype(1), error, bound))
        return direction * best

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
        lc, uc = wp.vec4f(wp.inf), wp.vec4f(wp.inf)
        if clip:
            lc = clip_cuts(g, al, c, yl, yu)
            uc = clip_cuts(g, au, c, yl, yu)
        upper_branch = Branch(c, g, au, e)
        peak, error = dtype(wp.inf), dtype(0)
        if g != dtype(0):
            if au != dtype(0):
                peak, error = maximum(upper_branch, lo, hi, yl, yu, clip, uc)
            elif yl <= -c and -c <= yu:
                peak = (-dtype(2) * c) / g
        lower = endpoint(
            Branch(c, g, al, e), au, lo, hi, yl, yu, clip, False, dtype(wp.inf), dtype(0), lc, uc
        )
        upper = endpoint(upper_branch, al, lo, hi, yl, yu, clip, True, peak, error, uc, lc)
        # Independently cap the maximum by splitting off the affine input
        # (S'' <= 1/4) and using the 1-Lipschitz bound on the quadratic
        # increment. This keeps coarse brackets useful at large scales.
        upper = wp.min(upper, add_product(dtype(0.125) * g, g, wp.max(au, dtype(0))))
        if not (wp.isfinite(lower) and wp.isfinite(upper) and lower <= upper):
            return top(dtype(wp.nan))
        return top(lower, upper)

    return transfer

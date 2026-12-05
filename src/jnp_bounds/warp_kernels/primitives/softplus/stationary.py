"""Sharp scalar quadratic transfer for softplus (Direct isolation for softplus)."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import upper_fma
from jnp_bounds.warp_kernels.common.scalar_math import (
    fused_multiply_add,
    reciprocal_f32_scaled,
    sqrt_f32_scaled,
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
    def jet(p: Branch, t: dtype):
        h = fma(p.a, t, p.g)
        d = t * h
        f, df, ddf = dtype(0), dtype(0), dtype(0)
        if wp.abs(d) <= dtype(0.125):
            # On the monotone arm, |q(ut)-c| <= |q(t)-c|. Differentiate
            # R' = integral u*(1-u)*phi'''(ut) du for the local jet.
            for i in range(4):
                outside = i == 0 or i == 3
                u = dtype(0.33000947820757187)
                weight = dtype(0.32607257743127307)
                if outside:
                    u, weight = dtype(0.06943184420297371), dtype(0.17392742256872693)
                if i >= 2:
                    u = dtype(1) - u
                offset = u * t
                local_h = fma(p.a, offset, p.g)
                b = fma(p.a, offset, local_h)
                y = fma(offset, local_h, p.c)
                e = wp.exp(-wp.abs(y))
                inv = dtype(1) / (dtype(1) + e)
                k = e * inv * inv
                skew = wp.copysign((dtype(1) - e) * inv, -y)
                a, b2 = dtype(p.a), b * b
                b_k = b * k
                aa_k = a * (a * k)
                fourth = fma(dtype(-6), k, dtype(1))
                fifth = skew * fma(dtype(-12), k, dtype(1))
                v3 = b_k * fma(b2, skew, dtype(6) * a)
                v4 = fma(b_k * b, fma(b2, fourth, (dtype(12) * a) * skew), dtype(12) * aa_k)
                v5 = b * fma(
                    b_k * b, fma(b2, fifth, (dtype(20) * a) * fourth),
                    (dtype(60) * aa_k) * skew,
                )
                w = weight * u * (dtype(1) - u)
                f += w * v3
                df += (w * u) * v4
                ddf += (w * u * u) * v5
        else:
            # Away from the center use (N,N',N'')/t. Reflection adds
            # an exact quadratic to phi, which cancels from all three.
            sign = wp.where(p.c > dtype(0), dtype(-1), dtype(1))
            center, g, a = -wp.abs(p.c), sign * p.g, sign * p.a
            b = fma(a, t, h * sign)
            y = fma(t, h * sign, center)
            e = wp.exp(-wp.abs(y))
            inv = dtype(1) / (dtype(1) + e)
            inv_c = dtype(1) / (dtype(1) + p.e)
            k = e * inv * inv
            small = e * inv
            correction = log1p((e - p.e) * inv_c)
            inv_t = dtype(1) / t
            s_c = p.e * inv_c
            change = (p.e - e) * inv_c * inv
            f = fma(g, s_c, fma(b, small, -dtype(2) * correction * inv_t))
            if y >= dtype(0):
                # Cancel the positive-tail affine term symbolically.
                change = fma(e, p.e, dtype(-1)) * inv_c * inv
                f = fma(-g, inv_c, fma(-b, small, -dtype(2) * (center + correction) * inv_t))
            df = fma(b * k, b, (g * inv_t) * change)
            skew = wp.copysign((dtype(1) - e) * inv, -y)
            ddf = fma((b * k) * b, b * skew, (dtype(6) * a) * (b * k))
        return f, df, ddf

    @wp.func
    def preimage(g: dtype, a: dtype, delta: wp.float64, near: bool):
        """Root on the center's monotone arm, or the other root."""
        # The discriminant can nearly cancel at a clipping tangency. Binary64
        # also avoids overflow/underflow of products of binary32 inputs.
        A, G = wp.float64(a), wp.float64(g)
        disc = fma64(wp.float64(4) * A, delta, G * G)
        t = dtype(wp.inf)
        if disc >= wp.float64(0):
            q = wp.float64(0.5) * (G + wp.copysign(sqrt_f32_scaled(disc), G))
            numerator, denominator = -q, A
            if near and q != wp.float64(0):
                numerator, denominator = delta, q
            if denominator != wp.float64(0):
                t = dtype(numerator * reciprocal_f32_scaled(denominator))
        return t

    @wp.func
    def maximum(p: Branch, lo: dtype, hi: dtype, yl: dtype, yu: dtype, clip: bool):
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
            d0 = wp.float64(lower) - wp.float64(p.c)
            d1 = wp.float64(upper) - wp.float64(p.c)
            if wp.abs(lo * fma(p.a, lo, p.g)) > wp.abs(dtype(d0)):
                lo = wp.max(lo, preimage(p.g, p.a, d0, True))
            if wp.abs(hi * fma(p.a, hi, p.g)) > wp.abs(dtype(d1)):
                hi = wp.min(hi, preimage(p.g, p.a, d1, True))
        t = dtype(wp.inf)
        error = dtype(0)
        # On this arm q' has a fixed sign. If |q'|² <= 6|a| everywhere,
        # phi''' has a fixed sign, as does its integral R'.
        twice_a = dtype(2) * p.a
        bmax = wp.max(wp.abs(fma(twice_a, lo, p.g)), wp.abs(fma(twice_a, hi, p.g)))
        if lo < hi and bmax * bmax > dtype(6) * wp.abs(p.a):
            fl, _, _ = jet(p, lo)
            fr, _, _ = jet(p, hi)
            if fl > dtype(0) and fr < dtype(0):
                l, u = lo, hi
                steps = wp.static(_BISECTION_STEPS)
                for _iteration in range(steps):
                    mid = dtype(0.5) * l + dtype(0.5) * u
                    fm, _, _ = jet(p, mid)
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
                t = preimage(p.g, a, wp.float64(level) - wp.float64(p.c), (i & 1) == 0)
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
        upper_branch = Branch(c, g, au, e)
        peak, error = dtype(wp.inf), dtype(0)
        if g != dtype(0):
            if au != dtype(0):
                peak, error = maximum(upper_branch, lo, hi, yl, yu, clip)
            elif yl <= -c and -c <= yu:
                peak = (-dtype(2) * c) / g
        lower = endpoint(
            Branch(c, g, al, e), au, lo, hi, yl, yu, clip, False, dtype(wp.inf), dtype(0)
        )
        upper = endpoint(upper_branch, al, lo, hi, yl, yu, clip, True, peak, error)
        # Independently cap the maximum by splitting off the affine input
        # (S'' <= 1/4) and using the 1-Lipschitz bound on the quadratic
        # increment. This keeps coarse brackets useful at large scales.
        upper = wp.min(upper, add_product(dtype(0.125) * g, g, wp.max(au, dtype(0))))
        if not (wp.isfinite(lower) and wp.isfinite(upper) and lower <= upper):
            return top(dtype(wp.nan))
        return top(lower, upper)

    return transfer

"""Register-local sharp scalar quadratic composition for sigmoid and tanh."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants._exact import coth_series
from jnp_bounds.primitive_constants.tanh import _TANH_T_SERIES
from jnp_bounds.warp_kernels.common.interval_arithmetic import upper_fma_function
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add, horner_function
from jnp_bounds.warp_kernels.common.transcendentals import transcendentals
from jnp_bounds.warp_kernels.composition.sharp import bisection_function, preimages_function, transfer_function

from .numerics import change_parts_function, series_terms_function


@cache
def stationary(dtype, dim, *, argument_scale=1, image_scale=1):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    upper_fma = upper_fma_function(dtype)
    _, expm1 = transcendentals(dtype)
    state_type = wp.types.vector(length=4, dtype=dtype)
    preimages = preimages_function(dtype)
    table = coth_series(single=dtype == wp.float32)
    coth = horner_function(dtype, table)
    coth_derivative = horner_function(dtype, [(2 * j + 1) * b for j, b in enumerate(table)])
    cuts_type = wp.types.vector(length=4, dtype=dtype)
    series_terms = series_terms_function(dtype)
    change_parts = change_parts_function(dtype)

    @wp.func
    def center(c: dtype) -> state_type:
        e = wp.exp(-wp.abs(c))
        den = dtype(1) + e
        k = wp.copysign(divide(dtype(1) - e, den), -c)
        return state_type(c, e, k, divide(e, den * den))

    @wp.func
    def linear(state: state_type, a: dtype) -> dtype:
        return state[3] * a

    @wp.func
    def ratio(state: state_type, d: dtype, y: dtype) -> dtype:
        c, ec, k, m = state[0], state[1], state[2], state[3]
        if wp.abs(d) <= dtype(wp.static(2 * _TANH_T_SERIES)):
            x = dtype(0.5) * d
            _, A, G = series_terms(x)
            return m * divide(dtype(0.5) * fma(k, G, A), fma(-k, x * G, dtype(1)))

        numerator, scale, denominator = change_parts(dtype(0.5) * c, dtype(0.5) * y, dtype(0.5) * d, ec)
        same_tail = (c <= dtype(0)) == (y <= dtype(0))
        relative_center = ec
        if same_tail:
            relative_center = wp.exp(wp.min(wp.where(c <= dtype(0), -d, d), dtype(0)))
        den_c = dtype(1) + ec
        scaled_slope = divide(relative_center, den_c * den_c)
        inverse = divide(dtype(1), d)
        secant = divide(numerator, denominator) * inverse
        return ((secant - scaled_slope) * inverse) * scale

    @wp.func(inline=True)
    def coefficient(
        state: state_type, g: dtype, a: dtype, h: dtype, t: dtype, d: dtype, y: dtype,
    ) -> dtype:
        if wp.abs(d) > dtype(wp.static(2 * _TANH_T_SERIES)):
            c, e, p = state[0], state[1], state[3]
            sign_c = wp.where(c <= dtype(0), dtype(1), dtype(-1))
            sign_y = wp.where(y <= dtype(0), dtype(1), dtype(-1))
            ey = wp.exp(-wp.abs(y))
            # The center tail is p*(1+e). Combine it with the composed
            # linear term before scaling by p and restore the asymptote.
            factor = fma(sign_c * g, t, dtype(1)) + e
            tail = sign_y * divide(ey, dtype(1) + ey)
            remainder = fma(-sign_c * p, factor, tail)
            if sign_c != sign_y:
                remainder = fma(-sign_c * p, factor, dtype(0.5) * (sign_c - sign_y)) + tail
            return divide(divide(remainder, t), t)
        c, e, k, p = state[0], state[1], state[2], state[3]
        sign_c = wp.where(c <= dtype(0), dtype(1), dtype(-1))
        x = dtype(0.5) * d
        _, A, G = series_terms(x)
        den = fma(-k, x * G, dtype(1))
        half_g = dtype(0.5) * g
        half_gh = half_g * h
        # h²/2 - a*x = g*h/2. Split a+k*g*h/2 into
        # a*(1-|k|) + |k|*(a+sign_c*g*h/2), using 1-|k| = 2e/(1+e).
        base = fma(sign_c * half_g, a * t, fma(sign_c * half_g, g, a))
        base = fma(wp.abs(k), base, a * divide(dtype(2) * e, dtype(1) + e))
        near = fma(A, fma(k * half_gh, x, (dtype(0.5) * h) * h), base)
        return p * divide(near, den)

    @wp.func
    def tangent(c: dtype, e: dtype, y: dtype, w: dtype) -> dtype:
        # Positive multiple (1+e)^2*(1+w) of S(c)-S(y)-(c-y)*S'(c).
        return fma(-e * (c - y), dtype(1) + w, (dtype(1) + e) * fma(-e, w, dtype(1)))

    @wp.func
    def separator_sign(state: state_type, y: dtype) -> dtype:
        c, e = state[0], state[1]
        w = wp.exp(y)
        B = tangent(c, e, y, w)
        if B <= dtype(0):
            return dtype(1)
        # dp = (S'(c)-S'(y))*dc²*dy²/e. Clearing the positive
        # denominators in the separator derivative gives left and right.
        dc, dy = dtype(1) + e, dtype(1) + w
        dp = fma(-wp.exp(y + c), dc * dc, dy * dy)
        left = dp * dp * fma((c - y) * e, dp, B * dy)
        right = ((dtype(2) * B) * B) * ((dc * dc) * fma(-w, w, dtype(1)))
        argument = y + dtype(2) * c
        scale = wp.exp(-wp.abs(argument))
        return wp.where(argument > dtype(0), left * scale - right, fma(-right, scale, left))

    bisect_separator = bisection_function(dtype, state_type, separator_sign)

    @wp.struct
    class Branch:
        state: state_type
        g: dtype
        a: dtype

    # The same residual runs at both endpoints and in the bisection loop.
    # A device call keeps its exponential temporaries out of the caller.
    @wp.func(inline=False)
    def H(p: Branch, t: dtype) -> dtype:
        h = fma(p.a, t, p.g)
        d = t * h
        slope = fma(p.a, t, h)
        c, ec, k = p.state[0], p.state[1], p.state[2]
        if wp.abs(d) <= dtype(2):
            # Let A=k/2-((d/2)coth(d/2)-1)/d. The second divided
            # difference b = S'(c)*A/(1-d*A). Clear its positive
            # denominator squared in H, using h*q'-2*a*d = g*h.
            dd = d * d
            A = fma(-d, coth(dd), dtype(0.5) * k)
            return fma(h, fma(p.g, A * A, -slope * coth_derivative(dd)), dtype(2) * p.a * A)

        # t³R' = t*(q'*S'(y)+g*S'(c)) - 2*(S(y)-S(c)).
        # Remove the common tail exponential, then multiply by sign(d)
        # and both squared sigmoid denominators to get the sign of R'/h.
        y = fma(t, h, c)
        ey = wp.exp(-wp.abs(y))
        decay = wp.exp(-wp.abs(d))
        rc, ry = ec, ey
        if (c <= dtype(0)) == (y <= dtype(0)):
            toward_zero = (c <= dtype(0)) == (d > dtype(0))
            rc = wp.where(toward_zero, decay, dtype(1))
            ry = wp.where(toward_zero, dtype(1), decay)
        dc, dy = dtype(1) + ec, dtype(1) + ey
        slopes = fma(slope * ry, dc * dc, (p.g * rc) * (dy * dy))
        return fma(wp.copysign(dtype(1), d) * t, slopes, (dtype(2) * (decay - dtype(1))) * (dc * dy))

    bisect = bisection_function(dtype, Branch, H)

    @wp.func
    def displacement(p: Branch, t: dtype) -> dtype:
        return t * fma(p.a, t, p.g)

    @wp.func(inline=True)
    def candidate(p: Branch, l: dtype, u: dtype, direction: dtype) -> dtype:
        t = dtype(0.5) * l + dtype(0.5) * u
        h = fma(p.a, t, p.g)
        d = t * h
        c, ec, k = p.state[0], p.state[1], p.state[2]
        value = dtype(0)
        if wp.abs(d) <= dtype(4):
            # R = secant * (a+g*h*A), A=k/2-d*C(d). The shared coth
            # series handles |d/2| <= 2; duplicate its argument once.
            v = dtype(0.5) * d
            small = coth(v * v)
            cd = fma(dtype(0.25), small, divide(dtype(0.0625), fma(v * v, small, dtype(1))))
            sign_c = wp.copysign(dtype(1), -c)
            half_g = dtype(0.5) * p.g * sign_c
            dc = dtype(1) + ec
            base = fma(half_g, p.a * t, fma(half_g, p.g, p.a))
            base = fma(wp.abs(k), base, p.a * divide(dtype(2) * ec, dc))
            factor = upper_fma(-direction * p.g * h, d * cd, direction * base)
            # Use the same tail reference for both arguments. |d| <= 4
            # bounds exp(sign_c*d), including across the sigmoid midpoint.
            x = sign_c * d
            delta = expm1(x)
            dy = fma(ec, delta, dc)
            secant = divide(ec * wp.where(x == dtype(0), dtype(1), divide(delta, x)), dc * dy)
            value = upper_fma(secant, factor, dtype(0))
        else:
            y = fma(t, h, c)
            ey = wp.exp(-wp.abs(y))
            # Clear both sigmoid denominators before subtracting the tangent.
            sign = wp.where(c <= dtype(0), direction, -direction)
            if (c <= dtype(0)) == (y <= dtype(0)):
                change = sign * (ey - ec)
            else:
                change = sign * fma(-ec, ey, dtype(1))
            gt = p.g * t
            base = fma(-direction * ec, gt, change) - direction * ec * fma(p.g, t, -gt)
            numerator = upper_fma(ec, change, fma(-direction * ey, ec * gt, base))
            dc, dy = dtype(1) + ec, dtype(1) + ey
            value = divide(divide(divide(numerator, dc * dc * dy), wp.abs(t)), wp.abs(t))
        if l == u:
            return value
        radius = wp.max(t - l, u - t)
        h = wp.max(wp.abs(fma(p.a, l, p.g)), wp.abs(fma(p.a, u, p.g)))
        twice_a = dtype(2) * p.a
        slope = wp.max(wp.abs(fma(twice_a, l, p.g)), wp.abs(fma(twice_a, u, p.g)))
        da, dh, db = p.a * radius, h * radius, slope * radius
        c = p.state[0]
        yl1, yu1 = c + displacement(p, l), c + displacement(p, u)
        distance = wp.max(wp.min(c, wp.min(yl1, yu1)), -wp.max(c, wp.max(yl1, yu1)))
        scale = wp.min(dtype(0.25), wp.exp(-distance))
        # Integrate |S''|, |S'''| and |S''''| over the argument segment.
        # At a stationary point half the resulting |R''| bound times radius²
        # covers the lost extremum for either a root or a separator bracket.
        error = dtype(0.5) * da * da + ((dtype(2) * da * db + da * dh) * h) * dtype(1.0 / 6.0)
        error += (h * db) * (h * db) * dtype(1.0 / 24.0)
        return fma(scale, error, value)

    @wp.func(inline=True)
    def branch(
        state: state_type, g: dtype, a: dtype, lo: dtype, hi: dtype, yl: dtype,
        direction: dtype, clip: bool, cuts: cuts_type,
    ) -> dtype:
        p = Branch(state, g, a)
        c = state[0]
        quadratic = a != dtype(0)
        v = dtype(-wp.inf)
        m = dtype(-wp.inf)
        dv = dtype(-wp.inf)
        if quadratic:
            v = divide(dtype(-0.5) * g, a)
            dv = v * (dtype(0.5) * g)
            m = c + dv
        if g == dtype(0):
            hi = wp.max(-lo, hi)
            lo = dtype(0)
        bound = dtype(-wp.inf)
        if quadratic and g != dtype(0):
            tstar = divide(-g, a)
            if lo <= tstar and tstar <= hi:
                bound = direction * linear(state, a)
        if g == dtype(0) and (not quadratic or c >= dtype(0)):
            return bound

        reflected = dtype(-2) * c
        low_vertex = bool(False)
        zero_vertex = bool(False)
        pair = bool(False)
        if c > dtype(0) and quadratic and m < -c:
            B = tangent(c, state[1], m, wp.exp(m))
            low_vertex = B <= dtype(0)
            zero_vertex = B == dtype(0)
            pair = B > dtype(0)
        if zero_vertex and lo <= v and v <= hi and yl <= m:
            bound = wp.max(bound, candidate(p, v, v, direction))

        # In normalized coordinates the vertex is the minimum. The
        # lower clip level splits the two arms only above that vertex.
        left_end, right_start = v, v
        if clip:
            if quadratic:
                lo = wp.max(lo, cuts[3])
            hi = wp.min(hi, cuts[2])
            # Near tangency the rounded level can clear the vertex while
            # the discriminant rounds negative. Keep both arms searchable
            # when the preimage solver reports a missing cut.
            if yl - c > dv and wp.isfinite(cuts[0]):
                left_end = wp.min(v, cuts[1])
                right_start = wp.max(v, cuts[0])

        for arm in range(2):
            left_arm = arm == 0
            l, u = lo, wp.min(hi, left_end)
            if not left_arm:
                l, u = wp.max(lo, right_start), hi
            if left_arm and pair:
                l = wp.max(l, preimages(g, a, reflected)[1])
            if l < u and (not left_arm or c < dtype(0) or low_vertex or pair):
                # On the right arm h >= 0. At the reflected
                # argument y=-c, S'(y)=S'(c) and H=-2*h²*b/d < 0
                # (by continuity at c=0). Each side has at most one
                # root. Only the left side can maximize R, only the
                # right side can minimize it.
                if not left_arm and (c <= dtype(0) or low_vertex or not quadratic):
                    cut = preimages(g, a, reflected)[0]
                    if direction > dtype(0):
                        u = wp.min(u, cut)
                    else:
                        l = wp.max(l, cut)
                if left_arm and pair:
                    # From y=-c to the vertex, h>0 and H is negative
                    # at both ends. The separator splits a possible
                    # rising/falling pair, in increasing offset order.
                    sl, su = bisect_separator(state, dtype(-2) * c - dtype(5), -c, True)
                    before = wp.clamp(preimages(g, a, wp.clamp(su - c, dv, reflected))[1], l, u)
                    after = wp.clamp(preimages(g, a, wp.clamp(sl - c, dv, reflected))[1], l, u)
                    if before < after:
                        bound = wp.max(bound, candidate(p, before, after, direction))
                    if direction > dtype(0):
                        l = after
                    else:
                        u = before
                if l < u:
                    fl, fu = H(p, l), H(p, u)
                    if zero_vertex and not left_arm and l == v:
                        fl = dtype(-1)
                    if zero_vertex and left_arm and u == v:
                        fu = dtype(1)
                    # R' = h*H up to a positive scale. The sign of
                    # h may change on the unrestricted left arm.
                    hl, hu = direction * fma(a, l, g), direction * fma(a, u, g)
                    rising = fl < dtype(0) and fu > dtype(0) and wp.min(hl, hu) <= dtype(0)
                    falling = fl > dtype(0) and fu < dtype(0) and wp.max(hl, hu) >= dtype(0)
                    endpoint = fl == dtype(0) or fu == dtype(0)
                    if rising or falling or endpoint:
                        if endpoint:
                            l = wp.where(fl == dtype(0), l, u)
                            u = l
                        else:
                            l, u = bisect(p, l, u, fl >= dtype(0))
                        bound = wp.max(bound, candidate(p, l, u, direction))
        return bound

    @wp.func(inline=True)
    def extrema(
        c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
        yl: dtype, yu: dtype, clip: bool, lower_cuts: cuts_type, upper_cuts: cuts_type,
    ):
        state = center(c)
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        for i in range(2):
            upper_branch = i != 0
            a = wp.where(upper_branch, au, al)
            flip = wp.where(a < dtype(0), dtype(-1), dtype(1))
            # For zero slope the quadratic is even; the sign bit identifies
            # which original root folds onto the positive normalized offset.
            offset_sign = wp.copysign(dtype(1), g * flip)
            reverse = offset_sign < dtype(0)
            normalized = state_type(c * flip, state[1], state[2] * flip, state[3])
            l, u = wp.where(reverse, -hi, lo), wp.where(reverse, -lo, hi)
            lower_level = wp.where(a < dtype(0), -yu, yl)
            direction = wp.where(upper_branch, flip, -flip)
            cuts = wp.where(upper_branch, upper_cuts, lower_cuts)
            # Reflecting the argument swaps levels but preserves near/far order.
            cuts = offset_sign * wp.where(a < dtype(0), cuts_type(cuts[2], cuts[3], cuts[0], cuts[1]), cuts)
            value = branch(normalized, wp.abs(g), wp.abs(a), l, u, lower_level, direction, clip, cuts)
            lower = wp.where(upper_branch, lower, -value)
            upper = wp.where(upper_branch, value, upper)
        return lower, upper, state

    return transfer_function(
        dtype, dim, linear, ratio, extrema, evaluate=coefficient,
        argument_scale=argument_scale, image_scale=image_scale,
    )

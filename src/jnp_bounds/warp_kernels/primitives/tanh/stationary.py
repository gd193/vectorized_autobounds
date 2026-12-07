"""Register-local sharp scalar quadratic composition for sigmoid and tanh."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.tanh import _TANH_T_SERIES
from jnp_bounds.warp_kernels.common.scalar_math import fast_divide_f32, fused_multiply_add
from jnp_bounds.warp_kernels.composition.sharp import bisection_function, preimages_function, transfer_function

from .numerics import change_parts_function, series_terms_function


@cache
def stationary(dtype, dim, *, argument_scale=1, image_scale=1):
    divide = fast_divide_f32 if dtype == wp.float32 else wp.div
    fma = fused_multiply_add(dtype)
    state_type = wp.types.vector(length=4, dtype=dtype)
    preimages = preimages_function(dtype)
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

    @wp.func(inline=True)
    def terms(state: state_type, d: dtype, y: dtype):
        c, ec, k, m = state[0], state[1], state[2], state[3]
        if wp.abs(d) <= dtype(wp.static(2 * _TANH_T_SERIES)):
            x = dtype(0.5) * d
            P, A, G = series_terms(x)
            Ap = fma(-G, G, dtype(-2) * P)
            u = x * G
            den = fma(-k, u, dtype(1))
            numerator = fma(k, G, A)
            # Differentiate the tanh addition formula in x=d/2.
            b = divide(dtype(0.5) * numerator, den)
            prime_numerator = fma(fma(k, fma(x, Ap, A), Ap), den, numerator * k * fma(-u, u, dtype(1)))
            bp = divide(dtype(0.25) * prime_numerator, den * den)
            return b, bp, m

        numerator, scale, denominator = change_parts(dtype(0.5) * c, dtype(0.5) * y, dtype(0.5) * d, ec)
        same_tail = (c <= dtype(0)) == (y <= dtype(0))
        relative_center = ec
        if same_tail:
            # Cancel scale analytically, including where both exponentials underflow.
            relative_center = wp.exp(wp.min(wp.where(c <= dtype(0), -d, d), dtype(0)))
        den_c = dtype(1) + ec
        scaled_slope = divide(relative_center, den_c * den_c)
        difference = divide(numerator, denominator)
        inverse = divide(dtype(1), d)
        secant = difference * inverse
        b = (secant - scaled_slope) * inverse
        bp = fma(secant, fma(-scale, difference, k), dtype(-2) * b) * inverse
        return b, bp, scale

    @wp.func
    def ratio(state: state_type, d: dtype, y: dtype) -> dtype:
        b, _, scale = terms(state, d, y)
        return b * scale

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
    def tangent(c: dtype, e: dtype, p: dtype, y: dtype, w: dtype) -> dtype:
        return divide(dtype(1), dtype(1) + e) - divide(w, dtype(1) + w) - p * (c - y)

    @wp.func
    def separator_sign(state: state_type, y: dtype) -> dtype:
        c, e, p = state[0], state[1], state[3]
        w = wp.exp(y)
        B = tangent(c, e, p, y, w)
        if B <= dtype(0):
            return dtype(1)
        # sign M' = sign((p-S'(y))²*(B+T)-2*B²*S''(y)), T=(c-y)*(p-S'(y)).
        denom_c, denom_y = dtype(1) + e, dtype(1) + w
        dp = divide(dtype(1), denom_c * denom_c) - divide(wp.exp(y + c), denom_y * denom_y)
        argument = y + dtype(2) * c
        scale = wp.exp(-wp.abs(argument))
        left = dp * dp * fma(c - y, e * dp, B)
        right = divide(dtype(2) * B * B * (dtype(1) - w), denom_y * denom_y * denom_y)
        return wp.where(argument > dtype(0), left * scale - right, fma(-right, scale, left))

    bisect_separator = bisection_function(dtype, state_type, separator_sign)

    @wp.struct
    class Branch:
        state: state_type
        g: dtype
        a: dtype

    @wp.func
    def H(p: Branch, t: dtype) -> dtype:
        h = fma(p.a, t, p.g)
        b, bp, _ = terms(p.state, t * h, fma(t, h, p.state[0]))
        return fma(h * fma(p.a, t, h), bp, dtype(2) * p.a * b)

    bisect = bisection_function(dtype, Branch, H)

    @wp.func
    def displacement(p: Branch, t: dtype) -> dtype:
        return t * fma(p.a, t, p.g)

    @wp.func(inline=True)
    def candidate(p: Branch, l: dtype, u: dtype, direction: dtype) -> dtype:
        t = dtype(0.5) * l + dtype(0.5) * u
        h = fma(p.a, t, p.g)
        value = coefficient(p.state, p.g, p.a, h, t, t * h, fma(t, h, p.state[0]))
        if l == u:
            return direction * value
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
        return fma(scale, error, direction * value)

    @wp.func(inline=True)
    def branch(
        state: state_type, g: dtype, a: dtype, lo: dtype, hi: dtype, yl: dtype, yu: dtype,
        direction: dtype, has_separator: bool,
    ) -> dtype:
        p = Branch(state, g, a)
        c = state[0]
        dl, du = yl - c, yu - c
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
            B = tangent(c, state[1], state[3], m, wp.exp(m))
            low_vertex = B <= dtype(0)
            zero_vertex = B == dtype(0)
            pair = B > dtype(0)
        if zero_vertex and lo <= v and v <= hi and yl <= m and m <= yu:
            bound = wp.max(bound, candidate(p, v, v, direction))

        for arm in range(2):
            left_arm = arm == 0
            l, u = lo, wp.min(hi, v)
            if not left_arm:
                l, u = wp.max(lo, v), hi
            active = l < u
            if left_arm:
                active = active and (c < dtype(0) or low_vertex or pair)
            if active:
                ql, qu = displacement(p, l), displacement(p, u)
                if left_arm:
                    active = qu <= du and dl <= ql
                    if ql > du:
                        l = preimages(g, a, du)[1]
                    if qu < dl:
                        u = preimages(g, a, dl)[1]
                    if pair:
                        l = wp.max(l, preimages(g, a, reflected)[1])
                else:
                    active = ql <= du and dl <= qu
                    if ql < dl:
                        l = preimages(g, a, dl)[0]
                    if qu > du:
                        u = preimages(g, a, du)[0]
                if active and l < u:
                    first_cut, last_cut = u, u
                    if left_arm and pair:
                        sl, su = -c, -c
                        # The normalized center is positive on this arm.
                        # The separator sign changes from positive at -2c-5 to negative at -c.
                        if has_separator:
                            sl, su = bisect_separator(state, dtype(-2) * c - dtype(5), -c, True)
                        first_cut = preimages(g, a, wp.clamp(su - c, dv, reflected))[1]
                        last_cut = preimages(g, a, wp.clamp(sl - c, dv, reflected))[1]
                        first_cut = wp.clamp(first_cut, l, u)
                        last_cut = wp.clamp(last_cut, l, u)
                        if first_cut < last_cut:
                            bound = wp.max(bound, candidate(p, first_cut, last_cut, direction))
                    if not left_arm and (c <= dtype(0) or low_vertex or not quadratic):
                        first_cut = wp.clamp(preimages(g, a, reflected)[0], l, u)
                        last_cut = first_cut
                    for part in range(2):
                        bl = wp.where(part == 0, l, last_cut)
                        bu = wp.where(part == 0, first_cut, u)
                        if bl < bu:
                            fl, fu = H(p, bl), H(p, bu)
                            if zero_vertex and not left_arm and bl == v:
                                fl = dtype(-1)
                            if zero_vertex and left_arm and bu == v:
                                fu = dtype(1)
                            if (fl < dtype(0) and fu > dtype(0)) or (fl > dtype(0) and fu < dtype(0)):
                                bl, bu = bisect(p, bl, bu, fl >= dtype(0))
                                bound = wp.max(bound, candidate(p, bl, bu, direction))
                            elif fl == dtype(0) or fu == dtype(0):
                                t = wp.where(fl == dtype(0), bl, bu)
                                bound = wp.max(bound, candidate(p, t, t, direction))
        return bound

    @wp.func(inline=True)
    def extrema(
        c: dtype, g: dtype, al: dtype, au: dtype, lo: dtype, hi: dtype,
        yl: dtype, yu: dtype, clip: bool, upper_cuts: cuts_type,
    ):
        state = center(c)
        al_c, au_c = al * c, au * c
        has_separator = c != dtype(0) and g != dtype(0) and (
            (al_c > dtype(0) and dtype(8) * al_c < g * g)
            or (au_c > dtype(0) and dtype(8) * au_c < g * g)
        )
        lower, upper = dtype(wp.inf), dtype(-wp.inf)
        for i in range(2):
            upper_branch = i != 0
            a = wp.where(upper_branch, au, al)
            flip = wp.where(a < dtype(0), dtype(-1), dtype(1))
            reverse = g * flip < dtype(0)
            normalized = state_type(c * flip, state[1], state[2] * flip, state[3])
            l, u = wp.where(reverse, -hi, lo), wp.where(reverse, -lo, hi)
            vl, vu = wp.where(a < dtype(0), -yu, yl), wp.where(a < dtype(0), -yl, yu)
            direction = wp.where(upper_branch, flip, -flip)
            value = branch(normalized, wp.abs(g), wp.abs(a), l, u, vl, vu, direction, has_separator)
            lower = wp.where(upper_branch, lower, -value)
            upper = wp.where(upper_branch, value, upper)
        return lower, upper, state

    return transfer_function(
        dtype, dim, linear, ratio, extrema, evaluate=coefficient,
        argument_scale=argument_scale, image_scale=image_scale,
    )

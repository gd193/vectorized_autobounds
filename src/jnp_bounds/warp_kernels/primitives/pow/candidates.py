"""Register-local candidates and scalar hooks for power composition."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.pow import inverse_parameters
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    interval_hull_function,
    interval_negative_function,
    normal_interval_arithmetic,
    normal_product_function,
    reciprocal_interval_function,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.composition.nodes import CenteredHooks, layout

from .enclosures import POW, power_image, power_side_function


@cache
def normal_fixed_valid(dtype, dim, exponent):
    types = layout(dtype, dim, 2)
    real, interval, prepared = types.real, types.interval, types.prepared
    normal = normal_interval_arithmetic(dtype)[0]
    normal_product = normal_product_function(dtype)
    count = types.count

    @wp.func(module="unique")
    def valid(p: prepared, slope: dtype, output: real) -> bool:
        c = p.r[0]
        check = (
            normal(p.U)
            and p.U[0] <= c
            and c <= p.U[1]
            and normal(interval(c, c))
            and normal(interval(output[0], output[0]))
            and normal(interval(slope, slope))
            and (
                slope != dtype(0)
                or wp.static(exponent == 0)
                or (c == dtype(0) and wp.static(exponent > 1))
            )
        )
        for i in range(wp.static(dim)):
            g = p.r[i + 1]
            z = interval(p.lo[i], p.hi[i])
            check = (
                check
                and normal(z)
                and z[0] <= dtype(0)
                and z[1] >= dtype(0)
                and normal(interval(g, g))
                and normal(interval(output[i + 1], output[i + 1]))
                and normal_product(slope, g)
                and (slope == dtype(0) or g == dtype(0) or output[i + 1] != dtype(0))
            )
        for i in range(wp.static(count)):
            a = interval(p.a[2 * i], p.a[2 * i + 1])
            check = check and normal(a) and a[0] <= a[1]
        return check

    return valid


@cache
def power_centered(dtype, dim, *, exponent, native):
    """Select a centered hook family from the static power parameters."""
    if exponent > 0 and not float(exponent).is_integer():
        return _fractional_centered(dtype, dim, exponent, native)
    return _normal_centered(dtype, dim, exponent, native)


def _fractional_centered(dtype, dim, exponent, native):
    types = layout(dtype, dim, 2)
    interval, prepared, real = types.interval, types.prepared, types.real
    add, points, point, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)
    try:
        top1 = POW.functions(dtype, 1, exponent=exponent, native=native)["top"]
    except NotImplementedError:
        image = power_image(dtype, exponent=exponent, native=native)
        inverse = reciprocal_interval_function(dtype)

        @wp.func(module="unique")
        def ratios(c: dtype, u: interval, curve: interval) -> interval:
            center = interval(c, c)
            derivative = mul(point(image(center), dtype(wp.static(exponent))), inverse(center))
            return add(derivative, mul(curve, add(u, interval(-c, -c))))

    else:

        @wp.func(module="unique")
        def ratios(c: dtype, u: interval, curve: interval) -> interval:
            return top1(c, u[0], u[1])

    @wp.func(module="unique")
    def offset(p: prepared) -> interval:
        c = p.r[0]
        return add(p.V, interval(-c, -c))

    @wp.func(module="unique")
    def active_terms(
        p: prepared,
        gi: dtype,
        gj: dtype,
        q: interval,
        a: interval,
        factor: interval,
        secant: interval,
    ):
        if gi == dtype(0) or gj == dtype(0):
            q = interval()
        zero_gradient = True
        for i in range(wp.static(dim)):
            zero_gradient = zero_gradient and p.r[i + 1] == dtype(0)
        if zero_gradient:
            factor = secant
        if a[0] == dtype(0) and a[1] == dtype(0):
            return q, interval()
        return q, mul(factor, a)

    @wp.func(module="unique")
    def valid(p: prepared, slope: dtype, output: real, curve: interval) -> bool:
        return p.U[0] <= p.r[0] and p.r[0] <= p.U[1] and not wp.isnan(curve[0])

    return CenteredHooks(
        ratios, offset, mul, add, points, point, active_terms, valid
    )


def _normal_centered(dtype, dim, exponent, native):
    types = layout(dtype, dim, 2)
    interval, prepared, real = types.interval, types.prepared, types.real
    regular, add, points, point, mul, _, _, _ = normal_interval_arithmetic(dtype)
    secant = POW.functions(dtype, 1, exponent=exponent, native=native)["top"]
    fixed_valid = normal_fixed_valid(dtype, dim, exponent)
    odd = (
        native != "ipow" and exponent >= 3 and int(exponent) == exponent and int(exponent) % 2 == 1
    )
    if odd:

        @wp.func(module="unique")
        def ratios(c: dtype, u: interval, curve: interval) -> interval:
            value = secant(c, u[0], u[1])
            if not regular(value):
                return add(secant(c, c, c), mul(curve, add(u, interval(-c, -c))))
            return value

    else:

        @wp.func(module="unique")
        def ratios(c: dtype, u: interval, curve: interval) -> interval:
            return secant(c, u[0], u[1])

    @wp.func(module="unique")
    def offset(p: prepared) -> interval:
        return p.offset

    @wp.func(module="unique")
    def active_terms(
        p: prepared,
        gi: dtype,
        gj: dtype,
        q: interval,
        a: interval,
        factor: interval,
        secant: interval,
    ):
        return q, mul(factor, a)

    @wp.func(module="unique")
    def valid(p: prepared, slope: dtype, output: real, curve: interval) -> bool:
        return fixed_valid(p, slope, output)

    return CenteredHooks(ratios, offset, mul, add, points, point, active_terms, valid)


def _positive_power_context(dtype, dim, exponent, native):
    constants = inverse_parameters(exponent, native, numpy_dtype(dtype))
    if constants is None:
        raise ValueError("Power candidates require inverse-map parameters")
    return (
        layout(dtype, dim, 2),
        corrected_interval_arithmetic(dtype),
        reciprocal_interval_function(dtype),
        constants,
    )


@cache
def inverse_map(dtype, dim, *, exponent, native):
    types, arithmetic, inverse, constants = _positive_power_context(
        dtype, dim, exponent, native
    )
    prepared, top, interval = types.prepared, types.top, types.interval
    pairs, rows, count = types.pairs, types.gradient_rows, types.count
    (p_lo, p_hi), (k_lo, k_hi), m, n = constants
    add, points, point, mul, _, _, _, _ = arithmetic
    image = power_image(dtype, exponent=exponent, native=native)
    weight_lower, weight_upper = (power_side_function(dtype, m, upper) for upper in (False, True))
    slope_lower, slope_upper = (power_side_function(dtype, n, upper) for upper in (False, True))
    convex = m[1] <= 0 or m[0] >= 1
    refine = m != (0.0, 0.0) and (convex or (m[0] >= 0 and m[1] <= 1))

    negative = interval_negative_function(dtype)

    @wp.func(module="unique")
    def candidate(p: prepared) -> top:
        c = p.r[0]
        domain = p.U
        offset = add(p.V, interval(-c, -c))
        cp = interval(c, c)
        invc = inverse(cp)
        s = image(cp)
        y = mul(image(domain), inverse(s))
        one = interval(dtype(1), dtype(1))
        power = interval(dtype(p_lo), dtype(p_hi))
        w = add(one, mul(mul(offset, invc), power))
        has_gradient = False
        for i in range(wp.static(dim)):
            has_gradient = has_gradient or p.r[wp.static(rows[i])] != dtype(0)
        if (
            not has_gradient
            or not (w[0] > dtype(0) and y[0] > dtype(0))
        ):
            return top(dtype(wp.nan))
        weight = interval()
        if wp.static(refine):
            neg = interval(dtype(-1), dtype(-1))
            inv3 = inverse(interval(dtype(3), dtype(3)))
            center = add(one, mul(add(w, neg), inv3))
            endpoint = weight_upper(w) if wp.static(convex) else weight_lower(w)
            chord = add(one, mul(add(interval(endpoint, endpoint), neg), inv3))
            if wp.static(convex):
                weight = interval(weight_lower(center), chord[1])
            else:
                weight = interval(chord[0], weight_upper(center))
        else:
            span = interval(wp.min(dtype(1), w[0]), wp.max(dtype(1), w[1]))
            weight = interval(weight_lower(span), weight_upper(span))
        curve_weight = mul(mul(invc, weight), interval(dtype(k_lo), dtype(k_hi)))
        segment = interval(wp.min(w[0], y[0]), wp.max(w[1], y[1]))
        sec = interval(slope_lower(segment), slope_upper(segment))
        scale = mul(mul(mul(s, invc), sec), power)
        result = top()
        for k in range(wp.static(count)):
            i, j = wp.static(rows[pairs[k][0]]), wp.static(rows[pairs[k][1]])
            gg = points(p.r[i], p.r[j])
            if wp.static(i != j):
                gg = point(gg, dtype(2))
            shift = mul(gg, curve_weight)
            a = interval(p.a[2 * k], p.a[2 * k + 1])
            value = mul(scale, add(a, negative(shift)))
            result[2 * k] = value[0]
            result[2 * k + 1] = value[1]
        return result

    return candidate


@cache
def endpoint_curvature(dtype, dim, *, exponent, native):
    types, arithmetic, inverse, constants = _positive_power_context(
        dtype, dim, exponent, native
    )
    prepared, top, interval = types.prepared, types.top, types.interval
    pairs, rows, count = types.pairs, types.gradient_rows, types.count
    (p_lo, p_hi), _, _, _ = constants
    add, points, point, mul, square, _, _, _ = arithmetic
    image = power_image(dtype, exponent=exponent, native=native)
    ratio2 = POW.functions(dtype, 2, exponent=exponent, native=native)["ratio"]
    power = 1 / 3 if native == "cbrt" else float(exponent)
    convex_power = power > 1
    ratio_increasing = (power - 1) * (power - 2) > 0

    negative = interval_negative_function(dtype)
    join = interval_hull_function(dtype)

    try:
        slope_bound = POW.functions(dtype, 1, exponent=exponent, native=native)["ratio"]
    except NotImplementedError:
        @wp.func(module="unique")
        def slope_bound(x: dtype, y: dtype) -> interval:
            segment = interval(wp.min(x, y), wp.max(x, y))
            return mul(interval(dtype(p_lo), dtype(p_hi)), mul(image(segment), inverse(segment)))

    @wp.func(module="unique")
    def spine(c: dtype, k: dtype, offset: interval):
        w = add(interval(dtype(1), dtype(1)), point(offset, k))
        return add(interval(c, c), mul(offset, w)), w

    @wp.func(module="unique")
    def endpoint_argument(c: dtype, k: dtype, offset: interval, upper: bool):
        v, w = spine(c, k, offset)
        va, wa = spine(c, k, interval(offset[0], offset[0]))
        vb, wb = spine(c, k, interval(offset[1], offset[1]))
        derivative = add(interval(dtype(1), dtype(1)), point(point(offset, k), dtype(2)))
        if derivative[0] >= dtype(0) or derivative[1] <= dtype(0):
            v = join(va, vb)
        span, weight = v, w
        pm = add(interval(dtype(p_lo), dtype(p_hi)), interval(dtype(-0.5), dtype(-0.5)))
        base_term = add(point(points(c, k), dtype(6)), interval(dtype(-1.5), dtype(-1.5)))
        sign = mul(derivative, add(mul(pm, square(derivative)), base_term))
        if sign[0] >= dtype(0) or sign[1] <= dtype(0):
            increasing = (sign[0] >= dtype(0)) == wp.static(convex_power)
            span, weight = vb, wb
            if increasing != upper:
                span, weight = va, wa
        x = span[0]
        if upper == wp.static(ratio_increasing):
            x = span[1]
        return x, square(weight), v

    @wp.func(module="unique")
    def candidate(p: prepared) -> top:
        c, domain = p.r[0], p.U
        offset = add(p.V, interval(-c, -c))
        if not domain[0] > dtype(0):
            return top(dtype(wp.nan))
        low, high = dtype(wp.inf), dtype(-wp.inf)
        coupled = True
        for k in range(wp.static(count)):
            i, j = wp.static(rows[pairs[k][0]]), wp.static(rows[pairs[k][1]])
            a = interval(p.a[2 * k], p.a[2 * k + 1])
            if p.r[i] != dtype(0) and p.r[j] != dtype(0):
                gg = points(p.r[i], p.r[j])
                if wp.static(i != j):
                    gg = point(gg, dtype(2))
                ratio = mul(a, inverse(gg))
                low, high = wp.min(low, ratio[0]), wp.max(high, ratio[1])
                coupled = coupled and wp.isfinite(ratio)
            else:
                coupled = coupled and a[0] == dtype(0) and a[1] == dtype(0)
        if not coupled or low > high:
            return top(dtype(wp.nan))
        xl, wl, vl = endpoint_argument(c, low, offset, False)
        xu, wu, vu = endpoint_argument(c, high, offset, True)
        derivative = slope_bound(c, c)
        ql = add(point(derivative, low), point(wl, ratio2(c, xl)[0]))[0]
        qu = add(point(derivative, high), point(wu, ratio2(c, xu)[1]))[1]
        sx, sy = wp.min(vl[0], vu[0]), domain[0]
        if wp.static(convex_power):
            sx, sy = wp.max(vl[1], vu[1]), domain[1]
        transport = slope_bound(sx, sy)[1]
        demand = point(add(interval(high, high), interval(-low, -low)), transport)
        width = add(interval(qu, qu), interval(-ql, -ql))
        pad = wp.max(dtype(0), point(add(demand, negative(width)), dtype(0.5))[1])
        if not (
            vl[0] > dtype(0)
            and vu[0] > dtype(0)
            and offset[0] <= dtype(0)
            and offset[1] >= dtype(0)
            and wp.isfinite(transport)
            and wp.isfinite(demand[1])
            and wp.isfinite(ql)
            and wp.isfinite(qu)
            and ql <= qu
        ):
            return top(dtype(wp.nan))
        both = add(interval(ql, qu), interval(-pad, pad))
        result = top()
        for k in range(wp.static(count)):
            i, j = wp.static(rows[pairs[k][0]]), wp.static(rows[pairs[k][1]])
            gg = points(p.r[i], p.r[j])
            if wp.static(i != j):
                gg = point(gg, dtype(2))
            value = mul(gg, both)
            result[2 * k] = value[0]
            result[2 * k + 1] = value[1]
        return result

    return candidate

"""Register-local candidates and scalar hooks for power composition."""

from functools import cache

import warp as wp

from jnp_bounds.primitive_constants.pow import inverse_parameters
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    normal_interval_arithmetic,
    normal_product_function,
    reciprocal_interval_function,
    value_range_intersection,
)
from jnp_bounds.warp_kernels.common.scalar_enclosures import numpy_dtype
from jnp_bounds.warp_kernels.composition.nodes import CenteredHooks, layout
from jnp_bounds.warp_kernels.composition.ranges import quadratic_value

from .enclosures import POW, power_image, power_side_function


@cache
def reciprocal_extrema(dtype, dim, *, unchecked=False, **params):
    """Evaluate the coefficient endpoint extrema using the prepared natural range."""
    if dim != 1:
        raise ValueError("Reciprocal extrema require one dimension")
    types = layout(dtype, dim, 2)
    interval, prepared, real, top = types.interval, types.prepared, types.real, types.top
    normal_product = normal_product_function(dtype)
    intersect = value_range_intersection(dtype)
    value_at = quadratic_value(dtype)
    normal, add, safe_points, safe_point, safe_mul, square, reciprocal, divide = (
        normal_interval_arithmetic(dtype)
    )

    @wp.func(module="unique")
    def negative(a: interval) -> interval:
        return interval(-a[1], -a[0])

    @wp.func(module="unique")
    def finite(value: interval) -> bool:
        return wp.isfinite(value[0]) and wp.isfinite(value[1])

    @wp.func(module="unique")
    def scale_quotient(numerator: interval, full: interval, invc2: interval) -> interval:
        result = safe_mul(safe_mul(numerator, invc2), reciprocal(full))
        if not normal(numerator) or not normal(result):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return result

    @wp.func(module="unique")
    def quotient(
        c: dtype, g: dtype, a: dtype, z: interval, full: interval, invc2: interval
    ) -> interval:
        numerator = add(
            square(interval(g, g)), safe_point(add(safe_point(z, g), interval(-c, -c)), a)
        )
        return scale_quotient(numerator, full, invc2)

    @wp.func(module="unique")
    def endpoint_quotient(c: dtype, g: dtype, a: dtype, z: dtype, invc2: interval) -> interval:
        return quotient(c, g, a, interval(z, z), value_at(c, g, a, z), invc2)

    @wp.func(module="unique")
    def bound(
        c: dtype,
        g: dtype,
        a: dtype,
        lo: dtype,
        hi: dtype,
        full: interval,
        invc2: interval,
        minimum: bool,
    ) -> interval:
        left, right = endpoint_quotient(c, g, a, lo, invc2), endpoint_quotient(c, g, a, hi, invc2)
        if not normal(left) or not normal(right):
            return interval(dtype(wp.nan), dtype(wp.nan))
        result = interval(wp.min(left[0], right[0]), wp.max(left[1], right[1]))
        if a != dtype(0):
            first = (c > dtype(0)) == minimum
            g2 = square(interval(g, g))
            numerator = interval(-g, -g)
            denominator = interval(a, a)
            if not first:
                numerator = add(safe_point(safe_points(a, c), dtype(2)), negative(g2))
                denominator = safe_points(a, g)
            if first or g != dtype(0):
                root = divide(numerator, denominator)
                if not (root[1] < lo or root[0] > hi):
                    critical = interval(dtype(wp.nan), dtype(wp.nan))
                    if finite(root):
                        if first:
                            critical = safe_point(invc2, -a)
                        else:
                            discriminant = add(
                                safe_point(safe_points(a, c), dtype(4)), negative(g2)
                            )
                            if finite(discriminant) and (
                                discriminant[0] > dtype(0) or discriminant[1] < dtype(0)
                            ):
                                critical = safe_mul(divide(safe_point(g2, a), discriminant), invc2)
                    if not finite(critical):
                        critical = quotient(c, g, a, interval(lo, hi), full, invc2)
                    if not normal(critical):
                        return interval(dtype(wp.nan), dtype(wp.nan))
                    result = interval(
                        wp.min(result[0], critical[0]), wp.max(result[1], critical[1])
                    )
        return result

    @wp.func(module="unique")
    def candidate(p: prepared, invc2: interval, slope: dtype, out: real, base: top) -> top:
        c, g = p.r[0], p.r[1]
        domain = p.natural_range
        valid = (
            normal(domain)
            and (domain[0] > dtype(0) or domain[1] < dtype(0))
            and normal(invc2)
            and invc2[0] > dtype(0)
            and wp.isfinite(out[0])
            and wp.isfinite(out[1])
            and normal_product(slope, g)
            and (g == dtype(0) or out[1] != dtype(0))
            and not wp.isnan(p.U[0])
        )
        if not valid:
            return top(dtype(wp.nan))
        lower = bound(c, g, p.a[1], p.lo[0], p.hi[0], domain, invc2, True)
        upper = bound(c, g, p.a[0], p.lo[0], p.hi[0], domain, invc2, False)
        if not normal(lower) or not normal(upper) or lower[0] > upper[1]:
            return top(dtype(wp.nan))
        result = interval(lower[0], upper[1])
        if p.U[0] > domain[0] or p.U[1] < domain[1]:
            linear_minus_c = add(p.offset, interval(-c, -c))
            numerator = add(
                square(interval(g, g)), safe_mul(linear_minus_c, interval(p.a[0], p.a[1]))
            )
            limited = scale_quotient(numerator, p.U, invc2)
            if normal(limited):
                result = intersect(result, limited)
        return top(result[0], result[1])

    return candidate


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
def power_centered(dtype, dim, *, exponent, native, unchecked=False):
    """Select a centered hook family from the static power parameters."""
    if unchecked:
        raise ValueError("Centered power requires checked arithmetic")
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
        ratios, offset, mul, add, points, point, active_terms, valid, offset_field="V"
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


def _positive_power_context(dtype, dim, exponent, native, unchecked):
    constants = inverse_parameters(exponent, native, numpy_dtype(dtype))
    if constants is None:
        raise ValueError("Power candidates require inverse-map parameters")
    return (
        layout(dtype, dim, 2),
        corrected_interval_arithmetic(dtype, unchecked=unchecked),
        reciprocal_interval_function(dtype),
        constants,
    )


@cache
def inverse_map(dtype, dim, *, exponent, native, unchecked=False):
    types, arithmetic, inverse, constants = _positive_power_context(
        dtype, dim, exponent, native, unchecked
    )
    prepared, real, top, interval = types.prepared, types.real, types.top, types.interval
    pairs, rows, count = types.pairs, types.gradient_rows, types.count
    (p_lo, p_hi), (k_lo, k_hi), m, n = constants
    add, points, point, mul, _, _, _, _ = arithmetic
    image = power_image(dtype, exponent=exponent, native=native)
    weight_lower, weight_upper = (power_side_function(dtype, m, upper) for upper in (False, True))
    slope_lower, slope_upper = (power_side_function(dtype, n, upper) for upper in (False, True))
    convex = m[1] <= 0 or m[0] >= 1
    refine = m != (0.0, 0.0) and (convex or (m[0] >= 0 and m[1] <= 1))

    @wp.func(module="unique")
    def candidate(p: prepared, curve: interval, slope: dtype, output: real, base: top) -> top:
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
            or not (domain[0] <= c <= domain[1])
            or wp.isnan(curve[0])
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
            value = mul(scale, add(a, interval(-shift[1], -shift[0])))
            result[2 * k] = value[0]
            result[2 * k + 1] = value[1]
        return result

    return candidate


@cache
def endpoint_curvature(dtype, dim, *, exponent, native, unchecked=False):
    types, arithmetic, inverse, constants = _positive_power_context(
        dtype, dim, exponent, native, unchecked
    )
    prepared, real, top, interval = types.prepared, types.real, types.top, types.interval
    pairs, rows, count = types.pairs, types.gradient_rows, types.count
    (p_lo, p_hi), _, _, _ = constants
    add, points, point, mul, square, _, _, _ = arithmetic
    image = power_image(dtype, exponent=exponent, native=native)
    try:
        ratio1 = POW.functions(dtype, 1, exponent=exponent, native=native)["ratio"]
    except NotImplementedError:
        ratio1 = None
    ratio2 = POW.functions(dtype, 2, exponent=exponent, native=native)["ratio"]
    power = 1 / 3 if native == "cbrt" else float(exponent)
    convex_power = power > 1
    ratio_increasing = (power - 1) * (power - 2) > 0

    @wp.func(module="unique")
    def join(a: interval, b: interval) -> interval:
        if wp.isnan(a[0]) or wp.isnan(a[1]) or wp.isnan(b[0]) or wp.isnan(b[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return interval(wp.min(a[0], b[0]), wp.max(a[1], b[1]))

    @wp.func(module="unique")
    def slope_bound(x: dtype, y: dtype) -> interval:
        if wp.static(ratio1 is not None):
            return ratio1(x, y)
        else:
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
    def candidate(p: prepared, curve: interval, slope: dtype, output: real, base: top) -> top:
        c, domain = p.r[0], p.U
        offset = add(p.V, interval(-c, -c))
        if not (domain[0] > dtype(0) and domain[0] <= c <= domain[1]) or wp.isnan(curve[0]):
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
                coupled = coupled and wp.isfinite(ratio[0]) and wp.isfinite(ratio[1])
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
        pad = wp.max(dtype(0), point(add(demand, interval(-width[1], -width[0])), dtype(0.5))[1])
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

"""Degree-two power composition in local registers.

The one-dimensional reciprocal uses fixed-size rational extrema.

For u=c+g*z+a*z² the quotient is (g²-c*a+g*a*z)/(c²*u),
monotonically decreasing in a. Each output endpoint therefore uses one a
endpoint and three z candidates: two box endpoints and one stationary root.
For c>0 the lower bound uses -g/a and the upper uses 2*c/g-g/a; c<0
reverses these roles. Outward candidate intervals include uncertain membership.

The coefficient box is optimized locally; it cannot recover dependence lost
by earlier compositions. Scalar pow fixed coefficients retain native semantics.
Required nonzero arithmetic intermediates must remain finite and normal;
unsupported scales return NaN top coefficients while retaining native fixed terms.
"""

from functools import cache

import warp as wp

from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.primitive_constants.pow import inverse_parameters

from ...common.composition import composition_domain
from ...common.degree_reduction import polynomial_range_function
from ...common.interval_arithmetic import (
    corrected_interval_arithmetic,
    normal_interval_arithmetic,
    normal_product_function,
    reciprocal_interval_function,
    value_range_intersection,
)
from ...common.scalar_enclosures import numpy_dtype
from ...common.types import dtype_to_vec2_map, enclosure_type
from ...protocols import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    TransferStages,
)
from .enclosures import POW, power_image, power_side_function


@cache
def reciprocal_functions(dtype: type, enclose: wp.Function) -> CompositionFunctions:
    interval = dtype_to_vec2_map[dtype]
    real = wp.types.vector(length=2, dtype=dtype)
    top = wp.types.vector(length=2, dtype=dtype)
    region = wp.types.vector(length=1, dtype=dtype)
    outer_type = enclosure_type(dtype, 2)
    normal_product = normal_product_function(dtype)
    intersect = value_range_intersection(dtype)

    normal, add, safe_points, safe_point, safe_mul, square, reciprocal, divide = (
        normal_interval_arithmetic(dtype)
    )

    @wp.func(module="unique")
    def negative(a: interval) -> interval:
        return interval(-a[1], -a[0])

    @wp.func(module="unique")
    def polynomial(c: dtype, g: dtype, a: dtype, z: dtype) -> interval:
        if a != dtype(0) and not normal_product(z, z):
            return interval(dtype(wp.nan), dtype(wp.nan))
        value = add(interval(c, c), add(safe_points(g, z), safe_point(square(interval(z, z)), a)))
        if not normal(value):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return value

    @wp.func(module="unique")
    def quadratic_range(c: dtype, g: dtype, a: dtype, lo: dtype, hi: dtype) -> interval:
        left, right = polynomial(c, g, a, lo), polynomial(c, g, a, hi)
        if not normal(left) or not normal(right):
            return interval(dtype(wp.nan), dtype(wp.nan))
        lower, upper = wp.min(left[0], right[0]), wp.max(left[1], right[1])
        if a != dtype(0):
            dl = add(interval(g, g), safe_point(safe_points(a, lo), dtype(2)))
            du = add(interval(g, g), safe_point(safe_points(a, hi), dtype(2)))
            if not normal(dl) or not normal(du):
                return interval(dtype(wp.nan), dtype(wp.nan))
            possible = (dl[0] <= dtype(0) and du[1] >= dtype(0)) or (
                dl[1] >= dtype(0) and du[0] <= dtype(0)
            )
            if possible:
                value = add(
                    interval(c, c),
                    negative(divide(square(interval(g, g)), safe_points(dtype(4), a))),
                )
                if not normal(value):
                    return interval(dtype(wp.nan), dtype(wp.nan))
                if a > dtype(0):
                    lower = wp.min(lower, value[0])
                else:
                    upper = wp.max(upper, value[1])
        return interval(lower, upper)

    @wp.struct
    class Context:
        full: interval
        domain: interval
        probe: dtype
        polynomial: interval

    @wp.func(module="unique")
    def prepare(r: real, a: top, lo: region, hi: region) -> Context:
        lower = quadratic_range(r[0], r[1], a[0], lo[0], hi[0])
        upper = quadratic_range(r[0], r[1], a[1], lo[0], hi[0])
        full = interval(lower[0], upper[1])
        domain = interval(wp.min(r[0], full[0]), wp.max(r[0], full[1]))
        valid = (
            wp.isfinite(r[0])
            and wp.isfinite(r[1])
            and wp.isfinite(a[0])
            and wp.isfinite(a[1])
            and a[0] <= a[1]
            and wp.isfinite(lo[0])
            and wp.isfinite(hi[0])
            and lo[0] <= hi[0]
            and wp.isfinite(domain[0])
            and wp.isfinite(domain[1])
            and (domain[0] > dtype(0) or domain[1] < dtype(0))
            and normal(lower)
            and normal(upper)
            and normal_product(r[0], r[0])
            and normal_product(r[1], r[1])
            and normal_product(r[0], a[0])
            and normal_product(r[0], a[1])
        )
        probe = dtype(0)
        if not valid:
            probe = dtype(wp.nan)
        return Context(full, domain, probe, full)

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        full = intersect(ctx.full, actual)
        ctx.full = full
        ctx.domain = interval(wp.min(c, full[0]), wp.max(c, full[1]))
        if not normal(full) or (ctx.domain[0] <= dtype(0) and ctx.domain[1] >= dtype(0)):
            ctx.probe = dtype(wp.nan)
        return ctx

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
        return quotient(c, g, a, interval(z, z), polynomial(c, g, a, z), invc2)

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
                    critical = quotient(c, g, a, interval(lo, hi), full, invc2)
                    if first:
                        value = safe_point(invc2, -a)
                        if finite(root) and finite(value):
                            critical = value
                    else:
                        discriminant = add(safe_point(safe_points(a, c), dtype(4)), negative(g2))
                        if (
                            finite(root)
                            and finite(discriminant)
                            and (discriminant[0] > dtype(0) or discriminant[1] < dtype(0))
                        ):
                            value = safe_mul(divide(safe_point(g2, a), discriminant), invc2)
                            if finite(value):
                                critical = value
                    if not normal(critical):
                        return interval(dtype(wp.nan), dtype(wp.nan))
                    result = interval(
                        wp.min(result[0], critical[0]), wp.max(result[1], critical[1])
                    )
        return result

    @wp.func(module="unique")
    def compose(r: real, a: top, lo: region, hi: region, outer: outer_type, ctx: Context):
        result, bounds = real(), top()
        probe = ctx.probe
        result[0] = outer.fixed[0]
        result[1] = outer.fixed[1] * r[1]
        inverse_c = reciprocal(interval(r[0], r[0]))
        invc2 = safe_mul(inverse_c, inverse_c)
        valid = (
            not wp.isnan(probe)
            and normal(inverse_c)
            and normal(invc2)
            and invc2[0] > dtype(0)
            and wp.isfinite(result[0])
            and wp.isfinite(result[1])
            and normal_product(outer.fixed[1], r[1])
            and (r[1] == dtype(0) or result[1] != dtype(0))
        )
        if not valid:
            bounds = top(dtype(wp.nan))
        else:
            lower = bound(r[0], r[1], a[1], lo[0], hi[0], ctx.polynomial, invc2, True)
            upper = bound(r[0], r[1], a[0], lo[0], hi[0], ctx.polynomial, invc2, False)
            if not normal(lower) or not normal(upper) or lower[0] > upper[1]:
                bounds = top(dtype(wp.nan))
            else:
                bounds[0] = lower[0]
                bounds[1] = upper[1]
                if ctx.full[0] > ctx.polynomial[0] or ctx.full[1] < ctx.polynomial[1]:
                    # The unrestricted extrema use point denominators. Also bound
                    # the quotient over all coefficients with the independent range
                    # as denominator, then intersect the two enclosures.
                    c, g = r[0], r[1]
                    linear_minus_c = add(safe_point(interval(lo[0], hi[0]), g), interval(-c, -c))
                    numerator = add(
                        square(interval(g, g)), safe_mul(linear_minus_c, interval(a[0], a[1]))
                    )
                    limited = scale_quotient(numerator, ctx.full, invc2)
                    if normal(limited):
                        clipped = intersect(interval(bounds[0], bounds[1]), limited)
                        bounds[0] = clipped[0]
                        bounds[1] = clipped[1]
            probe = bounds[0] + bounds[1]
        return result, bounds, probe

    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))


@cache
def _quadratic_types(dtype, dim):
    axes, pairs = quadratic_layout(dim)
    indices = tuple(1 + axes.index(i) for i in range(dim))
    real = wp.types.vector(length=dim + 1, dtype=dtype)
    top = wp.types.vector(length=2 * len(pairs), dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    return real, top, region, indices, pairs


@cache
def _normal_domain(dtype, dim):
    real, top, region, indices, pairs = _quadratic_types(dtype, dim)
    interval = dtype_to_vec2_map[dtype]
    count = len(pairs)
    polynomial_range = polynomial_range_function(dtype, dim, 2)
    intersect = value_range_intersection(dtype)
    normal, add, _, point, _, _, _, _ = normal_interval_arithmetic(dtype)

    @wp.struct
    class Context:
        linear_offset: interval
        full: interval
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real, a: top, lo: region, hi: region) -> Context:
        linear_offset = interval(dtype(0), dtype(0))
        valid = normal(interval(r[0], r[0]))
        for i in range(wp.static(dim)):
            g = r[wp.static(indices[i])]
            linear_offset = add(linear_offset, point(interval(lo[i], hi[i]), g))
            valid = valid and normal(interval(g, g)) and normal(interval(lo[i], hi[i]))
            valid = valid and lo[i] <= dtype(0) and hi[i] >= dtype(0)
        for k in range(wp.static(count)):
            ak = interval(a[2 * k], a[2 * k + 1])
            valid = valid and normal(ak) and ak[0] <= ak[1]
        full = polynomial_range(r, a, lo, hi)
        domain = interval(wp.min(r[0], full[0]), wp.max(r[0], full[1]))
        probe = dtype(0)
        if not valid or not normal(linear_offset) or not normal(full):
            probe = dtype(wp.nan)
        return Context(linear_offset, full, domain, probe)

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        ctx.full = intersect(ctx.full, actual)
        ctx.domain = interval(wp.min(c, ctx.full[0]), wp.max(c, ctx.full[1]))
        if not normal(ctx.full) or ctx.full[0] > ctx.full[1]:
            ctx.probe = dtype(wp.nan)
        return ctx

    return Context, prepare, restrict


@cache
def _multivariate_reciprocal(dtype, dim, enclose):
    """For u=c+l+q, propagate numerator gamma*g_i*g_j+(l-c)*a_ij."""
    real, top, region, indices, pairs = _quadratic_types(dtype, dim)
    interval, outer_type = dtype_to_vec2_map[dtype], enclosure_type(dtype, 2)
    Context, prepare, restrict = _normal_domain(dtype, dim)
    normal, add, points, point, mul, _, reciprocal, _ = normal_interval_arithmetic(dtype)
    normal_product = normal_product_function(dtype)
    count = len(pairs)

    @wp.func(module="unique")
    def compose(r: real, a: top, lo: region, hi: region, outer: outer_type, ctx: Context):
        result, bounds = real(), top()
        c = r[0]
        result[0] = outer.fixed[0]
        inverse_c = reciprocal(interval(c, c))
        inverse_u = reciprocal(ctx.full)
        zero_gradient = True
        valid = (
            not wp.isnan(ctx.probe)
            and normal(ctx.full)
            and ctx.full[0] <= c
            and c <= ctx.full[1]
            and (ctx.full[0] > dtype(0) or ctx.full[1] < dtype(0))
            and normal(inverse_c)
            and normal(inverse_u)
            and wp.isfinite(result[0])
        )
        for i in range(wp.static(dim)):
            g = r[wp.static(indices[i])]
            result[wp.static(indices[i])] = outer.fixed[1] * g
            valid = valid and wp.isfinite(result[wp.static(indices[i])])
            valid = valid and normal_product(outer.fixed[1], g)
            valid = valid and (g == dtype(0) or result[wp.static(indices[i])] != dtype(0))
            zero_gradient = zero_gradient and g == dtype(0)
        factor, denominator, offset_minus_c = interval(), interval(), interval()
        if zero_gradient:
            positive = mul(inverse_c, inverse_u)
            factor = interval(-positive[1], -positive[0])
            valid = valid and normal(factor)
        else:
            invc2 = mul(inverse_c, inverse_c)
            denominator = mul(invc2, inverse_u)
            offset_minus_c = add(ctx.linear_offset, interval(-c, -c))
            valid = valid and normal(invc2) and normal(denominator) and normal(offset_minus_c)
        probe = ctx.probe
        for k in range(wp.static(count)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            gi, gj = r[wp.static(indices[i])], r[wp.static(indices[j])]
            ak = interval(a[2 * k], a[2 * k + 1])
            value = interval(dtype(wp.nan), dtype(wp.nan))
            if zero_gradient:
                value = mul(ak, factor)
            else:
                curve = points(gi, gj)
                if wp.static(i != j):
                    curve = point(curve, dtype(2))
                numerator = add(curve, mul(offset_minus_c, ak))
                value = mul(numerator, denominator)
                valid = valid and normal(numerator)
            if not valid or not normal(value):
                value = interval(dtype(wp.nan), dtype(wp.nan))
            bounds[2 * k] = value[0]
            bounds[2 * k + 1] = value[1]
            probe += value[0] + value[1]
        return result, bounds, probe

    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))


@cache
def power_functions(dtype, dim, enclose, exponent, native):
    """Centered divided-difference transfer with optional positive-power candidates."""
    real, top, region, indices, pairs = _quadratic_types(dtype, dim)
    interval, outer_type = dtype_to_vec2_map[dtype], enclosure_type(dtype, 2)
    n = len(pairs)
    positive = exponent > 0 and not float(exponent).is_integer()
    if positive:
        context, prepare, restrict = composition_domain(dtype, dim, 2)
        add, points, point, mul, square, _, _, _ = corrected_interval_arithmetic(dtype)
    else:
        context, prepare, restrict = _normal_domain(dtype, dim)
        normal, add, points, point, mul, square, _, _ = normal_interval_arithmetic(dtype)
        normal_product = normal_product_function(dtype)
    try:
        first = POW.functions(dtype, 1, exponent=exponent, native=native)
    except NotImplementedError:
        if not positive:
            raise
        first = {}
    secant, ratio1 = first.get("top"), first.get("ratio")
    second = POW.functions(dtype, 2, exponent=exponent, native=native)
    native_terms, ratio2 = second["native"], second["ratio"]
    integer_square = native == "ipow" and exponent == 2
    odd_integer = (
        native != "ipow" and exponent >= 3 and int(exponent) == exponent and int(exponent) % 2 == 1
    )
    image = power_image(dtype, exponent=exponent, native=native) if positive else None
    inverse = reciprocal_interval_function(dtype) if positive else None
    constants = inverse_parameters(exponent, native, numpy_dtype(dtype)) if positive else None
    has_inverse = constants is not None
    p, kappa, m, n_power = constants or ((0.0, 0.0),) * 4

    weight_lower, weight_upper = (power_side_function(dtype, m, upper) for upper in (False, True))
    slope_lower, slope_upper = (
        power_side_function(dtype, n_power, upper) for upper in (False, True)
    )
    convex = m[1] <= 0 or m[0] >= 1
    refine = m != (0.0, 0.0) and (convex or (m[0] >= 0 and m[1] <= 1))
    p_lo, p_hi = p
    k_lo, k_hi = kappa
    # Static signs on x > 0 for noninteger p > 0: f'' has the sign of p(p-1),
    # f‴ that of p(p-1)(p-2). They orient f[x,y], f[c,c,x] and h‴.
    power = 1 / 3 if native == "cbrt" else float(exponent)
    convex_power = power > 1
    ratio_increasing = (power - 1) * (power - 2) > 0

    @wp.func(module="unique")
    def join(a: interval, b: interval):
        if wp.isnan(a[0]) or wp.isnan(a[1]) or wp.isnan(b[0]) or wp.isnan(b[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return interval(wp.min(a[0], b[0]), wp.max(a[1], b[1]))

    @wp.func(module="unique")
    def slope_bound(x: dtype, y: dtype):
        if wp.static(ratio1 is not None):
            return ratio1(x, y)
        else:
            segment = interval(wp.min(x, y), wp.max(x, y))
            return mul(interval(dtype(p_lo), dtype(p_hi)), mul(image(segment), inverse(segment)))

    @wp.func(module="unique")
    def spine(c: dtype, k: dtype, L: interval):
        w = add(interval(dtype(1), dtype(1)), point(L, k))
        return add(interval(c, c), mul(L, w)), w

    @wp.func(module="unique")
    def endpoint_argument(c: dtype, k: dtype, L: interval, upper: bool):
        """Ratio argument and squared weight for one endpoint of B_k over L.

        B_k(L) = f'(c)k + f[c,c,v](1+kL)² with v = c+L+kL². When h‴ has one
        sign, B_k is monotone and the endpoint comes from one end of L.
        f[c,c,.] is monotone, so one argument bounds it on the selected range.
        The spine range for the secant bound is returned as well.
        """
        one = interval(dtype(1), dtype(1))
        v, w = spine(c, k, L)
        va, wa = spine(c, k, interval(L[0], L[0]))
        vb, wb = spine(c, k, interval(L[1], L[1]))
        slope = add(one, point(point(L, k), dtype(2)))
        if slope[0] >= dtype(0) or slope[1] <= dtype(0):
            v = join(va, vb)
        span, weight = v, w
        pm = add(interval(dtype(p_lo), dtype(p_hi)), interval(dtype(-0.5), dtype(-0.5)))
        base_term = add(point(points(c, k), dtype(6)), interval(dtype(-1.5), dtype(-1.5)))
        sign = mul(slope, add(mul(pm, square(slope)), base_term))
        if sign[0] >= dtype(0) or sign[1] <= dtype(0):
            # sign(h‴) = sign(p(p-1))·sign; B_k increases where h‴ >= 0.
            increasing = (sign[0] >= dtype(0)) == wp.static(convex_power)
            span, weight = vb, wb
            if increasing != upper:
                span, weight = va, wa
        x = span[0]
        if upper == wp.static(ratio_increasing):
            x = span[1]
        return x, square(weight), v

    @wp.func(module="unique")
    def narrower(candidate: interval, prior: interval):
        return (
            wp.isfinite(candidate[0])
            and wp.isfinite(candidate[1])
            and candidate[1] - candidate[0] <= prior[1] - prior[0]
        )

    @wp.func(module="unique")
    def compose(r: real, a: top, lo: region, hi: region, outer: outer_type, ctx: context):
        result, bounds = real(), top()
        c = r[0]
        has_gradient = False
        if wp.static(positive):
            offset = interval(dtype(0), dtype(0))
            domain = ctx.domain
            value0, slope0 = outer.fixed[0], outer.fixed[1]
            valid = not wp.isnan(outer.top[0]) and domain[0] <= c and c <= domain[1]
        else:
            offset = ctx.linear_offset
            domain = ctx.full
            value0, slope0, _ = native_terms(c)
            valid = wp.isfinite(ctx.probe) and domain[0] <= c and c <= domain[1]
            valid = valid and normal(interval(value0, value0)) and normal(interval(slope0, slope0))
            valid = valid and (
                slope0 != dtype(0)
                or wp.static(exponent == 0)
                or (c == dtype(0) and wp.static(exponent > 1))
            )
        result[0] = value0
        for k in range(wp.static(dim)):
            result[k + 1] = slope0 * r[k + 1]
            if wp.static(positive):
                has_gradient = has_gradient or r[k + 1] != dtype(0)
                offset = add(offset, point(interval(lo[k], hi[k]), r[wp.static(indices[k])]))
            else:
                valid = valid and normal_product(slope0, r[k + 1])
        if wp.static(integer_square):
            slope = add(domain, add(interval(c, c), offset))
        elif wp.static(secant is None):
            derivative = mul(point(image(interval(c, c)), dtype(exponent)), inverse(interval(c, c)))
            slope = add(derivative, mul(outer.top, add(domain, interval(-c, -c))))
        else:
            slope = secant(c, domain[0], domain[1])
        if wp.static(odd_integer):  # noqa: SIM102 - prune the finite-normal fallback
            if not normal(slope):
                delta = add(domain, interval(-c, -c))
                slope = add(secant(c, c, c), mul(outer.top, delta))
        factor = slope
        if not wp.static(integer_square) and (
            not wp.static(positive) or offset[0] != dtype(0) or offset[1] != dtype(0)
        ):
            factor = add(slope, mul(outer.top, offset))
        curve_weight, scale = interval(), interval()
        alternatives = top()
        use = False
        if wp.static(has_inverse):
            invc = inverse(interval(c, c))
            s = image(interval(c, c))
            y = mul(image(domain), inverse(s))
            w = add(
                interval(dtype(1), dtype(1)),
                mul(mul(offset, invc), interval(dtype(p_lo), dtype(p_hi))),
            )
            use = has_gradient and w[0] > dtype(0) and y[0] > dtype(0)
            if use:
                one = interval(dtype(1), dtype(1))
                weight = interval()
                if wp.static(refine):
                    # Under density 2(1-t), Jensen and the endpoint chord bracket
                    # the moment; both lie inside the power range on [1, w].
                    neg = interval(dtype(-1), dtype(-1))
                    inv3 = inverse(interval(dtype(3), dtype(3)))
                    center = add(one, mul(add(w, neg), inv3))
                    if wp.static(convex):
                        endpoint = weight_upper(w)
                        ends = add(interval(endpoint, endpoint), neg)
                        chord = add(one, mul(ends, inv3))
                        weight = interval(weight_lower(center), chord[1])
                    else:
                        endpoint = weight_lower(w)
                        ends = add(interval(endpoint, endpoint), neg)
                        chord = add(one, mul(ends, inv3))
                        weight = interval(chord[0], weight_upper(center))
                else:
                    hull = interval(wp.min(dtype(1), w[0]), wp.max(dtype(1), w[1]))
                    weight = interval(weight_lower(hull), weight_upper(hull))
                curve_weight = mul(mul(invc, weight), interval(dtype(k_lo), dtype(k_hi)))
                segment = interval(wp.min(w[0], y[0]), wp.max(w[1], y[1]))
                sec = interval(slope_lower(segment), slope_upper(segment))
                scale = mul(mul(mul(s, invc), sec), interval(dtype(p_lo), dtype(p_hi)))
        probe = ctx.probe
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            gi, gj = r[wp.static(indices[i])], r[wp.static(indices[j])]
            gg = points(gi, gj)
            if wp.static(i != j):
                gg = point(gg, dtype(2))
            ak = interval(a[2 * k], a[2 * k + 1])
            if wp.static(positive):
                v = interval(dtype(0), dtype(0))
                if gg[0] != dtype(0) or gg[1] != dtype(0):
                    v = mul(outer.top, gg)
                if ak[0] != dtype(0) or ak[1] != dtype(0):
                    v = add(v, mul(factor, ak))
            else:
                principal = gg if wp.static(integer_square) else mul(outer.top, gg)
                v = add(principal, mul(factor, ak))
                if not normal(v):
                    v = interval(dtype(wp.nan), dtype(wp.nan))
            if wp.static(has_inverse):  # noqa: SIM102 - prune the inverse candidate
                if use:
                    curve = mul(gg, curve_weight)
                    alt = mul(scale, add(ak, interval(-curve[1], -curve[0])))
                    use = valid and narrower(alt, v)
                    alternatives[2 * k] = alt[0]
                    alternatives[2 * k + 1] = alt[1]
            if not valid:
                v = interval(dtype(wp.nan), dtype(wp.nan))
            bounds[2 * k] = v[0]
            bounds[2 * k + 1] = v[1]
            probe += v[0] + v[1]
        if wp.static(has_inverse):
            if use:
                bounds = alternatives
            if domain[0] > dtype(0) and domain[0] <= c <= domain[1]:
                low, high = dtype(wp.inf), dtype(-wp.inf)
                coupled = True
                for h in range(wp.static(n)):
                    i, j = wp.static(pairs[h][0]), wp.static(pairs[h][1])
                    gi, gj = r[wp.static(indices[i])], r[wp.static(indices[j])]
                    ak = interval(a[2 * h], a[2 * h + 1])
                    if gi != dtype(0) and gj != dtype(0):
                        gg = points(gi, gj)
                        if wp.static(i != j):
                            gg = point(gg, dtype(2))
                        norm = mul(ak, inverse(gg))
                        low, high = wp.min(low, norm[0]), wp.max(high, norm[1])
                        coupled = coupled and wp.isfinite(norm[0]) and wp.isfinite(norm[1])
                    else:
                        coupled = coupled and ak[0] == dtype(0) and ak[1] == dtype(0)
                if coupled and low <= high:
                    xl, wl, vl = endpoint_argument(c, low, offset, False)
                    xu, wu, vu = endpoint_argument(c, high, offset, True)
                    derivative = slope_bound(c, c)
                    ql = add(point(derivative, low), point(wl, ratio2(c, xl)[0]))[0]
                    qu = add(point(derivative, high), point(wu, ratio2(c, xu)[1]))[1]
                    # f[x,y] is monotone in both arguments with the sign of f''.
                    sx, sy = wp.min(vl[0], vu[0]), domain[0]
                    if wp.static(convex_power):
                        sx, sy = wp.max(vl[1], vu[1]), domain[1]
                    transport = slope_bound(sx, sy)[1]
                    demand = point(add(interval(high, high), interval(-low, -low)), transport)
                    width = add(interval(qu, qu), interval(-ql, -ql))
                    pad = wp.max(
                        dtype(0), point(add(demand, interval(-width[1], -width[0])), dtype(0.5))[1]
                    )
                    both = add(interval(ql, qu), interval(-pad, pad))
                    choose = (
                        vl[0] > dtype(0)
                        and vu[0] > dtype(0)
                        and offset[0] <= dtype(0)
                        and offset[1] >= dtype(0)
                        and wp.isfinite(transport)
                        and wp.isfinite(demand[1])
                        and wp.isfinite(ql)
                        and wp.isfinite(qu)
                        and ql <= qu
                    )
                    for k in range(wp.static(n)):
                        i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
                        gg = points(r[wp.static(indices[i])], r[wp.static(indices[j])])
                        if wp.static(i != j):
                            gg = point(gg, dtype(2))
                        value = mul(gg, both)
                        prior = interval(bounds[2 * k], bounds[2 * k + 1])
                        choose = choose and narrower(value, prior)
                        alternatives[2 * k] = value[0]
                        alternatives[2 * k + 1] = value[1]
                    if choose:
                        bounds = alternatives
        return result, bounds, probe

    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))


def composition_factory(dtype, dim, degree, enclose, *, exponent, native="ipow"):
    if exponent == -1:
        if dim == 1:
            return reciprocal_functions(dtype, enclose)
        return _multivariate_reciprocal(dtype, dim, enclose)
    return power_functions(dtype, dim, enclose, exponent, native)


def specialized_algorithm(*, integer=False) -> CompositionAlgorithm:
    return CompositionAlgorithm(
        "specialized",
        composition_factory,
        (CompositionCapability(2, (1, 2, 3)),),
        params=("exponent",) if integer else ("exponent", "native"),
    )

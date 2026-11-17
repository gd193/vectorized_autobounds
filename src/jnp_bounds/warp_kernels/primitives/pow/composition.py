"""Sharp one-dimensional quadratic reciprocal composition in local registers.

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

from ...common.composition import generic_composition_functions
from ...common.degree_reduction import polynomial_range_function
from ...common.interval_arithmetic import (
    normal_interval_arithmetic,
    normal_product_function,
    value_range_intersection,
)
from ...common.types import dtype_to_vec2_map, enclosure_type
from ...protocols import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    TransferStages,
)


@cache
def reciprocal_functions(dtype: type, enclose: wp.Function) -> CompositionFunctions:
    interval = dtype_to_vec2_map[dtype]
    real = wp.types.vector(length=2, dtype=dtype)
    top = wp.types.vector(length=2, dtype=dtype)
    region = wp.types.vector(length=1, dtype=dtype)
    outer_type = enclosure_type(dtype, 2)
    normal_product = normal_product_function(dtype)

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
        return Context(full, domain, probe)

    @wp.func(module="unique")
    def finite(value: interval) -> bool:
        return wp.isfinite(value[0]) and wp.isfinite(value[1])

    @wp.func(module="unique")
    def quotient(
        c: dtype, g: dtype, a: dtype, z: interval, full: interval, invc2: interval
    ) -> interval:
        numerator = add(
            square(interval(g, g)), safe_point(add(safe_point(z, g), interval(-c, -c)), a)
        )
        result = safe_mul(safe_mul(numerator, invc2), reciprocal(full))
        if not normal(numerator) or not normal(result):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return result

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
            lower = bound(r[0], r[1], a[1], lo[0], hi[0], ctx.full, invc2, True)
            upper = bound(r[0], r[1], a[0], lo[0], hi[0], ctx.full, invc2, False)
            if not normal(lower) or not normal(upper) or lower[0] > upper[1]:
                bounds = top(dtype(wp.nan))
            else:
                bounds[0] = lower[0]
                bounds[1] = upper[1]
            probe = bounds[0] + bounds[1]
        return result, bounds, probe

    return CompositionFunctions(enclose, TransferStages(prepare, compose))


@cache
def multivariate_reciprocal_functions(
    dtype: type, dim: int, enclose: wp.Function
) -> CompositionFunctions:
    """Direct degree-two rational transfer for a packed quadratic in 2D or 3D.

    For u=c+l+q, the top numerator is gamma*g_i*g_j+(l-c)*a_ij.
    The same coefficient witness supplies u and a_ij; an independently valid
    actual range may restrict u without certifying the entire coefficient box.
    """
    interval = dtype_to_vec2_map[dtype]
    axes, pairs = quadratic_layout(dim)
    indices = tuple(1 + axes.index(i) for i in range(dim))
    count = len(pairs)
    real = wp.types.vector(length=dim + 1, dtype=dtype)
    top = wp.types.vector(length=2 * count, dtype=dtype)
    region = wp.types.vector(length=dim, dtype=dtype)
    outer_type = enclosure_type(dtype, 2)
    polynomial_range = polynomial_range_function(dtype, dim, 2)
    intersect = value_range_intersection(dtype)
    normal, add, points, point, mul, _, reciprocal, _ = normal_interval_arithmetic(dtype)
    normal_product = normal_product_function(dtype)

    @wp.struct
    class Context:
        linear_offset: interval
        full: interval
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real, a: top, lo: region, hi: region) -> Context:
        linear_offset = interval(dtype(0), dtype(0))
        valid = normal(interval(r[0], r[0])) and r[0] != dtype(0)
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


def composition_factory(dtype, dim, degree, enclose, *, exponent, native):
    if exponent == -1 and native in ("pow", "reciprocal"):
        if dim == 1:
            return reciprocal_functions(dtype, enclose)
        return multivariate_reciprocal_functions(dtype, dim, enclose)
    return generic_composition_functions(dtype, dim, degree, enclose)


def specialized_algorithm() -> CompositionAlgorithm:
    return CompositionAlgorithm(
        "specialized",
        composition_factory,
        (CompositionCapability(2, (1, 2, 3)),),
        params=("exponent", "native"),
    )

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

from ...common.composition import generic_composition_functions
from ...common.interval_arithmetic import (
    normal_interval_arithmetic,
    normal_product_function,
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


def composition_factory(dtype, dim, degree, enclose, *, exponent, native):
    if exponent == -1 and native in ("pow", "reciprocal"):
        return reciprocal_functions(dtype, enclose)
    return generic_composition_functions(dtype, dim, degree, enclose)


def specialized_algorithm() -> CompositionAlgorithm:
    return CompositionAlgorithm(
        "specialized",
        composition_factory,
        (CompositionCapability(2, (1,)),),
        params=("exponent", "native"),
    )

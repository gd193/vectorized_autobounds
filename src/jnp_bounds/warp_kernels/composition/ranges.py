"""Composition's degree- and dimension-specific polynomial range rules."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    normal_interval_arithmetic,
    normal_product_function,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map


@cache
def quadratic_value(dtype):
    """Evaluate one point-coefficient quadratic at a point, outward."""
    interval = dtype_to_vec2_map[dtype]
    normal, add, points, point, _, square, _, _ = normal_interval_arithmetic(dtype)
    normal_product = normal_product_function(dtype)

    @wp.func(module="unique")
    def value(c: dtype, g: dtype, a: dtype, z: dtype) -> interval:
        if a != dtype(0) and not normal_product(z, z):
            return interval(dtype(wp.nan), dtype(wp.nan))
        result = add(interval(c, c), add(points(g, z), point(square(interval(z, z)), a)))
        if not normal(result):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return result

    return value


@cache
def quadratic_range(dtype):
    """Evaluate the two coefficient endpoint polynomials over a scalar interval."""
    interval = dtype_to_vec2_map[dtype]
    normal, add, points, point, _, square, _, divide = normal_interval_arithmetic(dtype)
    wide_add, _, wide_point, wide_mul, wide_square, _, _, _ = corrected_interval_arithmetic(dtype)
    value = quadratic_value(dtype)

    @wp.func(module="unique")
    def extremum(c: dtype, g: dtype, a: dtype, z: interval, minimum: bool) -> dtype:
        left, right = value(c, g, a, z[0]), value(c, g, a, z[1])
        if not normal(left) or not normal(right):
            return dtype(wp.nan)
        bound = wp.min(left[0], right[0]) if minimum else wp.max(left[1], right[1])
        # Only a convex minimum or concave maximum can occur at the vertex.
        if (minimum and a > dtype(0)) or (not minimum and a < dtype(0)):
            two_a = points(dtype(2), a)
            dl = add(interval(g, g), point(two_a, z[0]))
            du = add(interval(g, g), point(two_a, z[1]))
            if not normal(dl) or not normal(du):
                return dtype(wp.nan)
            possible = (dl[0] <= dtype(0) and du[1] >= dtype(0)) or (
                dl[1] >= dtype(0) and du[0] <= dtype(0)
            )
            if possible:
                ratio = divide(square(interval(g, g)), points(dtype(4), a))
                vertex = add(interval(c, c), interval(-ratio[1], -ratio[0]))
                if not normal(vertex):
                    return dtype(wp.nan)
                bound = wp.min(bound, vertex[0]) if minimum else wp.max(bound, vertex[1])
        return bound

    @wp.func(module="unique")
    def family(c: dtype, g: dtype, a: interval, z: interval) -> interval:
        lower, upper = extremum(c, g, a[0], z, True), extremum(c, g, a[1], z, False)
        result = interval(lower, upper)
        if normal(result):
            return result
        # Resolve vertex-arithmetic overflow with independent monomial hulls.
        return wide_add(interval(c, c), wide_add(wide_point(z, g), wide_mul(a, wide_square(z))))

    return family

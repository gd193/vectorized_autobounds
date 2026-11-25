"""Reusable scalar hook factories for quadratic path providers."""

from dataclasses import replace
from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    normal_interval_arithmetic,
    normal_product_function,
    value_range_intersection,
)
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.composition.nodes import PathHooks, hull, layout


@cache
def derivative_path(dtype, derivative):
    interval = dtype_to_vec2_map[dtype]
    add, _, point, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def slope(v: interval, u: interval) -> interval:
        if wp.isnan(v[0]) or wp.isnan(v[1]) or wp.isnan(u[0]) or wp.isnan(u[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return derivative(wp.min(v[0], u[0]), wp.max(v[1], u[1]))

    return PathHooks(slope, point, mul, add)


@cache
def secant_path(dtype, derivative, secant):
    hooks = derivative_path(dtype, derivative)
    interval = dtype_to_vec2_map[dtype]
    derivative_slope = hooks.slope
    intersect = value_range_intersection(dtype)

    @wp.func(module="unique")
    def slope(v: interval, u: interval) -> interval:
        return intersect(derivative_slope(v, u), secant(v, u))

    return replace(hooks, slope=slope)


@cache
def monotone_fixed_valid(dtype, dim):
    types = layout(dtype, dim, 2)
    prepared, real, interval = types.prepared, types.real, types.interval
    rows = types.gradient_rows
    normal = normal_interval_arithmetic(dtype)[0]
    normal_product = normal_product_function(dtype)

    @wp.func
    def valid(p: prepared, native_slope: dtype, out: real) -> bool:
        check = normal(interval(native_slope, native_slope)) and native_slope > dtype(0)
        check = check and normal(interval(p.r[0], p.r[0])) and normal(interval(out[0], out[0]))
        for i in range(wp.static(dim)):
            row = wp.static(rows[i])
            check = (
                check
                and normal(interval(p.r[row], p.r[row]))
                and normal(interval(out[row], out[row]))
                and normal_product(native_slope, p.r[row])
            )
        return check

    return valid


@cache
def monotone_path(dtype, dim, ratio, top1, domain_valid, *, increasing):
    """Bound secants on V × U and use finite-normal arithmetic."""
    types = layout(dtype, dim, 2)
    real, top, interval, prepared = types.real, types.top, types.interval, types.prepared
    normal, add, _, point, mul, _, _, _ = normal_interval_arithmetic(dtype)
    fixed_valid = monotone_fixed_valid(dtype, dim)
    include_center = hull(dtype)
    count = types.count
    ranges_t = wp.types.vector(length=4, dtype=dtype)
    lower_index, upper_index = (0, 1) if increasing else (1, 0)

    @wp.func(module="unique")
    def slope(v: interval, u: interval) -> interval:
        left, right = ratio(v[0], u[0]), ratio(v[1], u[1])
        ranges = ranges_t(left[0], left[1], right[0], right[1])
        return interval(ranges[wp.static(2 * lower_index)], ranges[wp.static(2 * upper_index + 1)])

    @wp.func(module="unique")
    def finish(p: prepared, native_slope: dtype, out: real, value: top) -> top:
        admitted = include_center(p.r[0], p.U)
        good = fixed_valid(p, native_slope, out) and normal(admitted)
        good = good and admitted[0] <= admitted[1] and domain_valid(p.V, admitted)
        zero_gradient = True
        for i in range(wp.static(dim)):
            zero_gradient = zero_gradient and p.r[i + 1] == dtype(0)
            z = interval(p.lo[i], p.hi[i])
            good = good and normal(z) and z[0] <= dtype(0) and z[1] >= dtype(0)
        center_slope = interval()
        if zero_gradient:
            center_slope = top1(p.r[0], admitted[0], admitted[1])
        for i in range(wp.static(count)):
            a = interval(p.a[2 * i], p.a[2 * i + 1])
            good = good and normal(a) and a[0] <= a[1]
            if zero_gradient:
                result = mul(center_slope, a)
                value[2 * i] = result[0]
                value[2 * i + 1] = result[1]
        if not good:
            return top(dtype(wp.nan))
        return value

    return PathHooks(slope, point, mul, add, finish=finish)


@cache
def bounded_gate_secant_range_function(dtype: type, derivative_upper: float) -> wp.Function:
    """Secant cap for f(x)=x*h(x), 0<=h<=1 and 0<=h'<=K.

    For full path u and linear path v, D(u,v)=h(u)+v*sec_h(u,v).
    Thus D lies in [0,1]+linear*[0,K], including coincident arguments.
    """
    interval = dtype_to_vec2_map[dtype]
    add, _, _, _, _, mul_nonneg, _, _ = corrected_interval_arithmetic(dtype)

    @wp.func(module="unique")
    def secant_range(linear: interval, full: interval) -> interval:
        return add(
            interval(dtype(0), dtype(1)),
            mul_nonneg(linear, interval(dtype(0), dtype(wp.static(derivative_upper)))),
        )

    return secant_range

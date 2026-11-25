"""Softplus scalar hooks and register-local quadratic candidates."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import corrected_interval_arithmetic
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.composition.nodes import PathHooks, layout

from .numerics import softplus_secant_function


@cache
def clip_curvature(dtype):
    interval = dtype_to_vec2_map[dtype]

    @wp.func
    def clip(p: interval) -> interval:
        if wp.isnan(p[0]) or wp.isnan(p[1]):
            return interval(dtype(wp.nan), dtype(wp.nan))
        return interval(wp.max(dtype(0), p[0]), wp.min(dtype(0.125), p[1]))

    return clip


@cache
def path_hooks(dtype, *, unchecked):
    secant = softplus_secant_function(dtype)
    interval = dtype_to_vec2_map[dtype]
    clip = clip_curvature(dtype)
    add, _, point, _, _, _, nonneg_mul, _ = corrected_interval_arithmetic(
        dtype, unchecked=unchecked
    )

    @wp.func(module="unique")
    def slope(v: interval, u: interval) -> interval:
        # TODO: Native secant rounding can invert the endpoints by one ULP.
        left, right = secant(v[0], u[0]), secant(v[1], u[1])
        return interval(
            wp.where(left < dtype(0), dtype(0), wp.where(left > dtype(1), dtype(1), left)),
            wp.where(right < dtype(0), dtype(0), wp.where(right > dtype(1), dtype(1), right)),
        )

    return PathHooks(slope, point, nonneg_mul, add, curvature=clip, unchecked_safe=True)


@cache
def softplus_scalar(dtype, dim, *, unchecked):
    if unchecked:
        raise ValueError("The scalar Softplus candidate requires checked arithmetic")
    if dim != 1:
        raise ValueError("The scalar Softplus candidate requires one dimension")
    types = layout(dtype, dim, 2)
    prepared, real, top, interval = types.prepared, types.real, types.top, types.interval
    add, points, point, _, square, _, _, _ = corrected_interval_arithmetic(
        dtype, unchecked=unchecked
    )
    clip = clip_curvature(dtype)

    @wp.func(module="unique")
    def candidate(p: prepared, scalar_top: interval, slope: dtype, output: real, base: top) -> top:
        q = clip(scalar_top)
        g = p.r[1]
        z = interval(p.lo[0], p.hi[0])
        left = square(add(interval(g, g), point(z, p.a[0])))
        right = square(add(interval(g, g), point(z, p.a[1])))
        lo = add(points(slope, p.a[0]), points(q[0], left[0]))
        hi = add(points(slope, p.a[1]), points(q[1], right[1]))
        upper = wp.max(p.a[1], dtype(0))
        cap = add(point(points(q[1], g), g), interval(upper, upper))
        return top(lo[0], wp.min(hi[1], cap[1]))

    return candidate


@cache
def softplus_convex(dtype, dim, *, unchecked):
    interval = dtype_to_vec2_map[dtype]
    point_nonneg = corrected_interval_arithmetic(dtype, unchecked=unchecked)[7]

    @wp.func(module="unique")
    def candidate(a: interval, slope: dtype, base: interval, diagonal: bool):
        anchor = point_nonneg(a, slope)
        # Record NaN before the device min/max functions can suppress it.
        anchor_sum = anchor[0] + anchor[1]
        base_sum = base[0] + base[1]
        if wp.static(unchecked):
            # Opposite infinities may also trigger a safe checked retry.
            failed = wp.isnan(anchor_sum + base_sum)
        else:
            failed = wp.isnan(anchor_sum) or wp.isnan(base_sum)
        if diagonal:
            return interval(wp.min(anchor[0], base[1]), base[1]), failed
        return interval(wp.min(anchor[0], base[0]), wp.max(anchor[1], base[1])), failed

    return candidate

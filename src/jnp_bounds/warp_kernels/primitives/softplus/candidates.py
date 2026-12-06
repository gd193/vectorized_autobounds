"""Softplus scalar hooks and register-local quadratic candidates."""

from functools import cache

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import corrected_interval_arithmetic
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map
from jnp_bounds.warp_kernels.composition.nodes import PathHooks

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
def path_hooks(dtype):
    secant = softplus_secant_function(dtype)
    interval = dtype_to_vec2_map[dtype]
    clip = clip_curvature(dtype)
    add, _, point, _, _, _, nonneg_mul, _ = corrected_interval_arithmetic(
        dtype
    )

    @wp.func(module="unique")
    def slope(v: interval, u: interval) -> interval:
        # TODO: Native secant rounding can invert the endpoints by one ULP.
        left, right = secant(v[0], u[0]), secant(v[1], u[1])
        return interval(
            wp.where(left < dtype(0), dtype(0), wp.where(left > dtype(1), dtype(1), left)),
            wp.where(right < dtype(0), dtype(0), wp.where(right > dtype(1), dtype(1), right)),
        )

    return PathHooks(slope, point, nonneg_mul, add, curvature=clip)


@cache
def softplus_convex(dtype, dim):
    interval = dtype_to_vec2_map[dtype]
    point_nonneg = corrected_interval_arithmetic(dtype)[7]

    @wp.func(module="unique")
    def candidate(a: interval, slope: dtype, base: interval, diagonal: bool):
        anchor = point_nonneg(a, slope)
        # Record NaN before the device min/max functions can suppress it.
        anchor_sum = anchor[0] + anchor[1]
        base_sum = base[0] + base[1]
        failed = wp.isnan(anchor_sum) or wp.isnan(base_sum)
        if diagonal:
            return interval(wp.min(anchor[0], base[1]), base[1]), failed
        return interval(wp.min(anchor[0], base[0]), wp.max(anchor[1], base[1])), failed

    return candidate

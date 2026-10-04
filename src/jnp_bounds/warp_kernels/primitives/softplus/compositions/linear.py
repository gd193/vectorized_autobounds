"""Specialized degree-1 Softplus transfer in thread-local registers."""

from functools import cache

import warp as wp

from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
    get_enclosure_types,
)
from jnp_bounds.warp_kernels.primitives.softplus import softplus_functions


@cache
def softplus_linear_composition_functions(dtype: type, dim: int, unchecked: bool = False) -> tuple:
    """Linear box transfer, reusable inside standalone or fused kernels."""
    if dim not in (1, 2, 3):
        raise ValueError("Softplus composition supports dimensions 1, 2, 3")
    if unchecked:
        return softplus_linear_composition_functions(dtype, dim, False)
    interval = dtype_to_vec2_map[dtype]
    add, _, _, mul, _, _, _, _ = corrected_interval_arithmetic(dtype)
    enclose, _ = softplus_functions(dtype, 1)
    outer_t = get_enclosure_types(dtype)[0]
    real_t = wp.types.vector(length=1, dtype=dtype)
    top_t = wp.types.vector(length=2 * dim, dtype=dtype)
    region_t = wp.types.vector(length=dim, dtype=dtype)
    axes, _ = quadratic_layout(dim)

    @wp.struct
    class Context:
        domain: interval
        probe: dtype

    @wp.func
    def prepare(r: real_t, a: top_t, lo: region_t, hi: region_t) -> Context:
        delta = interval(dtype(0), dtype(0))
        for k in range(wp.static(dim)):
            i = wp.static(axes[k])
            delta = add(delta, mul(interval(a[2 * k], a[2 * k + 1]), interval(lo[i], hi[i])))
        full = add(interval(r[0], r[0]), delta)
        domain = interval(wp.min(r[0], full[0]), wp.max(r[0], full[1]))
        return Context(domain, domain[0] + domain[1])

    @wp.func
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result, top = real_t(), top_t()
        result[0] = outer.p0
        slope = interval(outer.p1_l, outer.p1_u)
        for k in range(wp.static(dim)):
            value = mul(slope, interval(a[2 * k], a[2 * k + 1]))
            top[2 * k] = value[0]
            top[2 * k + 1] = value[1]
        return result, top, ctx.probe

    return prepare, enclose, compose

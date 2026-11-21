"""Specialized degree-3 Softplus transfer in thread-local registers."""

import warp as wp

from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    interval_power_functions,
    value_range_intersection,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
    enclosure_type,
)
from jnp_bounds.warp_kernels.protocols import CompositionFunctions, TransferStages


def softplus_cubic_composition_functions(
    dtype: type, dim: int, enclose: wp.Function
) -> CompositionFunctions:
    """Signed 1D cubic quotient, reusable inside standalone or fused kernels."""
    if dim != 1:
        raise ValueError("Specialized cubic Softplus composition requires dimension 1")
    interval = dtype_to_vec2_map[dtype]
    add, _, point, mul, square, _, _, _ = corrected_interval_arithmetic(dtype)
    (cube,) = interval_power_functions(dtype)
    intersect = value_range_intersection(dtype)
    outer_t = enclosure_type(dtype, 3)
    real_t = wp.types.vector(length=3, dtype=dtype)
    top_t = wp.types.vector(length=2, dtype=dtype)
    region_t = wp.types.vector(length=1, dtype=dtype)

    @wp.struct
    class Context:
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real_t, a: top_t, lo: region_t, hi: region_t) -> Context:
        z = interval(lo[0], hi[0])
        delta = add(point(z, r[1]), add(point(square(z), r[2]), mul(interval(a[0], a[1]), cube(z))))
        full = add(interval(r[0], r[0]), delta)
        domain = interval(wp.min(r[0], full[0]), wp.max(r[0], full[1]))
        return Context(domain, domain[0] + domain[1])

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        ctx.domain = intersect(ctx.domain, actual)
        ctx.probe = ctx.domain[0] + ctx.domain[1]
        return ctx

    @wp.func(module="unique")
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result, top = real_t(), top_t()
        z, aa = interval(lo[0], hi[0]), interval(a[0], a[1])
        w = add(interval(r[2], r[2]), mul(aa, z))
        v = add(interval(r[1], r[1]), mul(z, w))
        cross = add(point(w, dtype(2) * r[1]), mul(z, square(w)))
        value = add(
            add(point(aa, outer.fixed[1]), point(cross, outer.fixed[2])),
            mul(outer.top, cube(v)),
        )
        result[0] = outer.fixed[0]
        result[1] = outer.fixed[1] * r[1]
        result[2] = outer.fixed[1] * r[2] + outer.fixed[2] * r[1] * r[1]
        top[0] = value[0]
        top[1] = value[1]
        return result, top, ctx.probe

    return CompositionFunctions(enclose, TransferStages(prepare, compose, restrict))

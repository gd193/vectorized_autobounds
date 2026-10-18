"""Degree-2 sin/cos transfer in thread-local registers.

Mirrors ``jax_enclosures.primitives.sin.composition``: for u = c + l + q,
B_ij = gamma_ij*Q*g_i*g_j + D*A_ij, with Q the elemental degree-2 top
coefficient over hull({c}, L) (the orchestration encloses on ctx.domain) and
D the range of f' over hull(L, Y). Interval steps use the directed-rounding
operations of ``common.interval_arithmetic``; fixed coefficients are native.
"""

from functools import cache

import warp as wp

from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.warp_kernels.common.interval_arithmetic import corrected_interval_arithmetic
from jnp_bounds.warp_kernels.common.types import dtype_to_vec2_map, get_enclosure_types
from jnp_bounds.warp_kernels.protocols import (
    CompositionAlgorithm,
    CompositionCapability,
    CompositionFunctions,
    TransferStages,
)

from .enclosures import derivative_range_function


@cache
def transfer_functions(order: int, dtype: type, dim: int, degree: int, enclose: wp.Function):
    """prepare/compose stages for f = sin^(order) with a quadratic or affine input."""
    if degree != 2 or dim not in (1, 2, 3):
        raise ValueError("Sin/cos transfer supports degree 2 in dimensions 1, 2, 3")
    add, _, point, mul, square, mul_nonneg, _, _ = corrected_interval_arithmetic(dtype)
    slope_range = derivative_range_function(dtype, order, 1)
    interval = dtype_to_vec2_map[dtype]
    axes, pairs = quadratic_layout(dim)
    indices = tuple(1 + axes.index(i) for i in range(dim))
    n = len(pairs)
    real_t = wp.types.vector(length=dim + 1, dtype=dtype)
    top_t = wp.types.vector(length=2 * n, dtype=dtype)
    region_t = wp.types.vector(length=dim, dtype=dtype)
    outer_t = get_enclosure_types(dtype)[1]

    @wp.struct
    class Context:
        linear: interval
        full: interval
        domain: interval
        probe: dtype

    @wp.func(module="unique")
    def prepare(r: real_t, a: top_t, lo: region_t, hi: region_t) -> Context:
        linear = interval(dtype(0), dtype(0))
        quadratic = interval(dtype(0), dtype(0))
        for i in range(wp.static(dim)):
            linear = add(linear, point(interval(lo[i], hi[i]), r[wp.static(indices[i])]))
        linear = add(interval(r[0], r[0]), linear)
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            ak = interval(a[2 * k], a[2 * k + 1])
            if wp.static(i == j):
                # square() returns 0 <= lower <= upper.
                quadratic = add(quadratic, mul_nonneg(ak, square(interval(lo[i], hi[i]))))
            else:
                quadratic = add(
                    quadratic, mul(ak, mul(interval(lo[i], hi[i]), interval(lo[j], hi[j])))
                )
        full = add(linear, quadratic)
        domain = interval(wp.min(r[0], linear[0]), wp.max(r[0], linear[1]))
        return Context(linear, full, domain, linear[0] + linear[1] + full[0] + full[1])

    @wp.func(module="unique")
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result = real_t()
        result[0] = outer.p0
        for i in range(wp.static(dim)):
            result[i + 1] = outer.p1 * r[i + 1]
        q = interval(outer.p2_l, outer.p2_u)
        span_lo = wp.min(ctx.linear[0], ctx.full[0])
        span_hi = wp.max(ctx.linear[1], ctx.full[1])
        d = slope_range(
            span_lo,
            span_hi,
            wp.sin(span_lo),
            wp.cos(span_lo),
            wp.sin(span_hi),
            wp.cos(span_hi),
        )
        top = top_t()
        # NaN reaches this sum before any min/max could drop it.
        probe = ctx.probe
        for k in range(wp.static(n)):
            i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
            curve = point(point(q, r[wp.static(indices[i])]), r[wp.static(indices[j])])
            if wp.static(i != j):
                curve = point(curve, dtype(2))
            value = add(curve, mul(d, interval(a[2 * k], a[2 * k + 1])))
            probe += value[0] + value[1]
            top[2 * k] = value[0]
            top[2 * k + 1] = value[1]
        return result, top, probe

    return CompositionFunctions(enclose, TransferStages(prepare, compose))


def transfer_algorithm(order: int) -> CompositionAlgorithm:
    """The default ("standard") algorithm, matching the JAX registration."""
    return CompositionAlgorithm(
        "standard",
        lambda dtype, dim, degree, enclose: transfer_functions(order, dtype, dim, degree, enclose),
        (CompositionCapability(2, (1, 2, 3)),),
    )

"""Specialized degree-2 Softplus transfer in thread-local registers."""

import warp as wp

from jnp_bounds.polynomial_layout import quadratic_layout
from jnp_bounds.warp_kernels.common.interval_arithmetic import (
    corrected_interval_arithmetic,
    value_range_intersection,
)
from jnp_bounds.warp_kernels.common.types import (
    dtype_to_vec2_map,
    enclosure_type,
)
from jnp_bounds.warp_kernels.protocols import CompositionFunctions, TransferStages

from ..numerics import softplus_secant_function


def softplus_quadratic_composition_functions(
    dtype: type, dim: int, enclose: wp.Function
) -> CompositionFunctions:
    """Existing quadratic transfer; its fast path has a checked retry."""
    if dim not in (1, 2, 3):
        raise ValueError("Softplus composition supports dimensions 1, 2, 3")
    return CompositionFunctions(
        enclose,
        _quadratic_stages(dtype, dim, unchecked=False),
        _quadratic_stages(dtype, dim, unchecked=True) if dim > 1 else None,
    )


def _quadratic_stages(dtype: type, dim: int, *, unchecked: bool) -> TransferStages:
    secant = softplus_secant_function(dtype)
    intersect = value_range_intersection(dtype)
    add, points, point, mul, square, mul_nonneg, nonneg_mul, point_nonneg = (
        corrected_interval_arithmetic(dtype, unchecked=unchecked)
    )
    interval = dtype_to_vec2_map[dtype]
    axes, pairs = quadratic_layout(dim)
    indices = tuple(1 + axes.index(i) for i in range(dim))
    n = len(pairs)
    real_t = wp.types.vector(length=dim + 1, dtype=dtype)
    top_t = wp.types.vector(length=2 * n, dtype=dtype)
    region_t = wp.types.vector(length=dim, dtype=dtype)
    outer_t = enclosure_type(dtype, 2)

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
            monomial = interval(dtype(0), dtype(0))
            if wp.static(i == j):
                monomial = square(interval(lo[i], hi[i]))
            else:
                monomial = mul(interval(lo[i], hi[i]), interval(lo[j], hi[j]))
            ak = interval(a[2 * k], a[2 * k + 1])
            if wp.static(i == j):
                # square() returns 0 <= lower <= upper.
                quadratic = add(quadratic, mul_nonneg(ak, monomial))
            else:
                quadratic = add(quadratic, mul(ak, monomial))
        full = add(linear, quadratic)
        domain = interval(wp.min(r[0], linear[0]), wp.max(r[0], linear[1]))
        if wp.static(dim == 1):
            domain = interval(wp.min(domain[0], full[0]), wp.max(domain[1], full[1]))
        return Context(linear, full, domain, linear[0] + linear[1] + full[0] + full[1])

    @wp.func(module="unique")
    def restrict(ctx: Context, c: dtype, actual: interval) -> Context:
        ctx.full = intersect(ctx.full, actual)
        if wp.static(dim == 1):
            ctx.domain = ctx.full
            if not wp.isnan(ctx.full[0]):
                ctx.domain = interval(wp.min(c, ctx.full[0]), wp.max(c, ctx.full[1]))
        # Preserve an empty intersection in the probe used for the checked retry.
        ctx.probe = ctx.linear[0] + ctx.linear[1] + ctx.full[0] + ctx.full[1]
        return ctx

    @wp.func(module="unique")
    def compose(r: real_t, a: top_t, lo: region_t, hi: region_t, outer: outer_t, ctx: Context):
        result = real_t()
        result[0] = outer.fixed[0]
        for i in range(wp.static(dim)):
            result[i + 1] = outer.fixed[1] * r[i + 1]
        p = interval(wp.max(dtype(0), outer.top[0]), wp.min(dtype(0.125), outer.top[1]))
        top = top_t()
        # NaN reaches these sums before any min/max could drop it.
        probe = ctx.probe
        if wp.static(dim == 1):
            g = r[1]
            z = interval(lo[0], hi[0])
            left = square(add(interval(g, g), point(z, a[0])))
            right = square(add(interval(g, g), point(z, a[1])))
            lower = add(points(outer.fixed[1], a[0]), points(p[0], left[0]))
            upper = add(points(outer.fixed[1], a[1]), points(p[1], right[1]))
            cap = add(
                point(points(p[1], g), g), interval(wp.max(a[1], dtype(0)), wp.max(a[1], dtype(0)))
            )
            top[0] = lower[0]
            top[1] = wp.min(upper[1], cap[1])
        else:
            # TODO: audit endpoint ordering for tiny boxes: native secant
            # rounding can invert these endpoints by one ULP.
            d = interval(secant(ctx.linear[0], ctx.full[0]), secant(ctx.linear[1], ctx.full[1]))
            # Softplus secant slopes lie in (0, 1): clamp (keeping -0) to use
            # the nonnegative product. Only rounding outside [0, 1] is removed.
            d = interval(
                wp.where(d[0] < dtype(0), dtype(0), wp.where(d[0] > dtype(1), dtype(1), d[0])),
                wp.where(d[1] < dtype(0), dtype(0), wp.where(d[1] > dtype(1), dtype(1), d[1])),
            )
            alternative = top_t()
            extent = region_t()
            scale = dtype(0)
            for i in range(wp.static(dim)):
                extent[i] = wp.max(wp.abs(lo[i]), wp.abs(hi[i]))
                scale = wp.max(scale, extent[i])
            if scale == dtype(0):
                scale = dtype(1)
            for i in range(wp.static(dim)):
                extent[i] = extent[i] / scale
            width, alt_width = dtype(0), dtype(0)
            for k in range(wp.static(n)):
                i, j = wp.static(pairs[k][0]), wp.static(pairs[k][1])
                ai = interval(a[2 * k], a[2 * k + 1])
                curve = point(point(p, r[wp.static(indices[i])]), r[wp.static(indices[j])])
                if wp.static(i != j):
                    curve = point(curve, dtype(2))
                value = add(curve, nonneg_mul(d, ai))
                base = point_nonneg(ai, outer.fixed[1])  # p1 = exp(...) >= 0
                probe += value[0] + value[1] + base[0] + base[1]
                candidate = interval(wp.min(base[0], value[0]), wp.max(base[1], value[1]))
                if wp.static(i == j):
                    candidate = interval(wp.min(base[0], value[1]), value[1])
                top[2 * k] = value[0]
                top[2 * k + 1] = value[1]
                alternative[2 * k] = candidate[0]
                alternative[2 * k + 1] = candidate[1]
                weight = extent[i] * extent[j]
                width += (value[1] - value[0]) * weight
                alt_width += (candidate[1] - candidate[0]) * weight
            if alt_width < width:
                top = alternative
        return result, top, probe

    return TransferStages(prepare, compose, restrict)

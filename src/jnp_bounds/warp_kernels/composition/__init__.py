"""Register-local Warp composition functions."""

from functools import cache

import warp as wp

from jnp_bounds.primitives import catalog
from jnp_bounds.warp_kernels.composition import nodes
from jnp_bounds.warp_kernels.protocols import as_warp_dtype
from jnp_bounds.warp_kernels.registry import get_enclosure


class _Math:
    """Bind scalar and layout helpers shared by composition implementations."""

    def __init__(self, provider, items, dtype, dim, degree):
        self.dtype, self.dim, self.degree = dtype, dim, degree
        self.types = nodes.layout(dtype, dim, degree)
        self.params = dict(items)
        self.implementation = catalog.warp_implementation(provider)
        self.hooks = self.implementation.hooks
        enclosure = get_enclosure(provider.primitive, dtype, degree, provider.id, items)
        include_center = nodes.hull(dtype)
        interval = self.types.interval

        @wp.func
        def elemental(center: dtype, domain: interval) -> interval:
            return enclosure(center, domain[0], domain[1]).top

        @wp.func
        def centered_curve(center: dtype, domain: interval) -> interval:
            return elemental(center, include_center(center, domain))

        self.elemental = elemental
        self.centered_curve = centered_curve
        self.native = self.hooks.fixed(dtype, degree, **self.params)
        self.fixed = nodes.fixed(dtype, dim, degree)

    def alternative(self, name):
        factory = dict(self.hooks.candidates)[name]
        return factory(self.dtype, self.dim, **self.params)


def generic(math):
    prepared = math.types.prepared
    native, fixed, elemental = math.native, math.fixed, math.elemental
    substitute = nodes.generic(math.dtype, math.dim, math.degree)

    @wp.func
    def evaluate(p: prepared):
        curve = elemental(p.r[0], p.U)
        f, s, k = native(p.r[0])
        top = substitute(p, curve, s, k)
        return fixed(p.r, f, s, k), top

    return evaluate


def path(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    hooks = math.hooks.path(math.dtype, math.dim, **math.params)
    slope = hooks.slope
    transfer = nodes.path(math.dtype, math.dim, hooks)
    centered_curve = math.centered_curve

    @wp.func
    def evaluate(p: prepared):
        secant = slope(p.V, p.U)
        curve = centered_curve(p.r[0], p.V)
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top = transfer(p, curve, secant, s, output)
        return output, top

    return evaluate


def log(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    hooks = math.hooks.path(math.dtype, math.dim, **math.params)
    slope = hooks.slope
    transfer = nodes.path(math.dtype, math.dim, hooks)
    centered_curve = math.centered_curve
    weights = nodes.extents(math.dtype, math.dim, math.degree)
    select = nodes.select(math.dtype, math.dim, math.degree)
    centered = math.alternative("centered")

    @wp.func
    def evaluate(p: prepared):
        secant = slope(p.V, p.U)
        curve = centered_curve(p.r[0], p.V)
        other_curve = centered_curve(p.r[0], p.U)
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top = transfer(p, curve, secant, s, output)
        proposed = centered(p, other_curve, s, output)
        top = select(top, proposed, weights(p.lo, p.hi))
        return output, top

    return evaluate


def sharp_scalar(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    extrema = math.hooks.stationary(math.dtype, math.dim, **math.params)

    @wp.func
    def evaluate(p: prepared):
        f, s, k = native(p.r[0])
        return fixed(p.r, f, s, k), extrema(p)

    return evaluate


def softplus_scalar(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    hooks = math.hooks.path(math.dtype, math.dim, **math.params)
    slope = hooks.slope
    transfer = nodes.path(math.dtype, math.dim, hooks)
    centered_curve = math.centered_curve
    weights = nodes.extents(math.dtype, math.dim, math.degree)
    select = nodes.select(math.dtype, math.dim, math.degree)
    softplus_scalar = math.alternative("softplus_scalar")

    @wp.func
    def evaluate(p: prepared):
        secant = slope(p.V, p.U)
        curve = centered_curve(p.r[0], p.V)
        other_curve = centered_curve(p.r[0], p.U)
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top = transfer(p, curve, secant, s, output)
        proposed = softplus_scalar(p, other_curve, s)
        top = select(top, proposed, weights(p.lo, p.hi))
        return output, top

    return evaluate


def softplus_convex(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    hooks = math.hooks.path(math.dtype, math.dim, **math.params)
    slope = hooks.slope
    transfer = nodes.path_convex(math.dtype, math.dim, hooks, math.alternative("softplus_convex"))
    centered_curve = math.centered_curve

    @wp.func
    def evaluate(p: prepared):
        secant = slope(p.V, p.U)
        curve = centered_curve(p.r[0], p.V)
        f, s, k = native(p.r[0])
        top = transfer(p, curve, secant, s)
        return fixed(p.r, f, s, k), top

    return evaluate


def centered(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    hooks = math.hooks.centered(math.dtype, math.dim, **math.params)
    transfer = nodes.centered(math.dtype, math.dim, hooks)
    centered_curve = math.centered_curve

    @wp.func
    def evaluate(p: prepared):
        curve = centered_curve(p.r[0], p.U)
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top, _ = transfer(p, curve, s, output)
        return output, top

    return evaluate


def positive_power(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    hooks = math.hooks.centered(math.dtype, math.dim, **math.params)
    transfer = nodes.centered(math.dtype, math.dim, hooks)
    centered_curve = math.centered_curve
    weights = nodes.extents(math.dtype, math.dim, math.degree)
    select = nodes.select(math.dtype, math.dim, math.degree)
    inverse_map = math.alternative("inverse_map")
    endpoint_curvature = math.alternative("endpoint_curvature")

    @wp.func
    def evaluate(p: prepared):
        curve = centered_curve(p.r[0], p.U)
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top, good = transfer(p, curve, s, output)
        if good:
            extent = weights(p.lo, p.hi)
            winner = select(top, inverse_map(p), extent)
            top = select(winner, endpoint_curvature(p), extent)
        return output, top

    return evaluate


def reciprocal(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    valid = math.hooks.reciprocal_valid(math.dtype, math.dim, **math.params)
    transfer = nodes.reciprocal(math.dtype, math.dim, valid)

    @wp.func
    def evaluate(p: prepared):
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top, _ = transfer(p, s, output)
        return output, top

    return evaluate


def reciprocal_extrema(math):
    prepared = math.types.prepared
    native, fixed = math.native, math.fixed
    valid = math.hooks.reciprocal_valid(math.dtype, math.dim, **math.params)
    transfer = nodes.reciprocal(math.dtype, math.dim, valid)
    weights = nodes.extents(math.dtype, math.dim, math.degree)
    select = nodes.select(math.dtype, math.dim, math.degree)
    extrema = math.alternative("reciprocal_extrema")

    @wp.func
    def evaluate(p: prepared):
        f, s, k = native(p.r[0])
        output = fixed(p.r, f, s, k)
        top, inverse_square = transfer(p, s, output)
        proposed = extrema(p, inverse_square, s, output)
        top = select(top, proposed, weights(p.lo, p.hi))
        return output, top

    return evaluate


def cubic(math):
    prepared = math.types.prepared
    native, fixed, centered_curve = math.native, math.fixed, math.centered_curve
    cubic = nodes.cubic(math.dtype, math.dim)

    @wp.func
    def evaluate(p: prepared):
        curve = centered_curve(p.r[0], p.U)
        f, s, k = native(p.r[0])
        top = cubic(p, curve, s, k)
        return fixed(p.r, f, s, k), top

    return evaluate


def bind(binding, implementation):
    return _compose(
        binding.provider, binding.params, as_warp_dtype(binding.dtype),
        binding.dim, binding.degree, implementation,
    )


@cache
def _compose(provider, params, dtype, dim, degree, implementation):
    math = _Math(provider, params, dtype, dim, degree)
    enclosure, box, interval = math.types.enclosure, math.types.box, math.types.interval
    prepare = nodes.parts(dtype, dim, degree, supplied_range=True)
    evaluate = implementation(math)
    value_range = math.implementation.value_range
    image = None if value_range is None else value_range(dtype, **math.params)
    if image is None:
        range_parts = nodes.parts(dtype, dim, degree, supplied_range=False)

        @wp.func
        def output_range(output: enclosure, X: box, admitted: interval) -> interval:
            return range_parts(output.fixed, output.remainder, X.lower, X.upper, interval()).U
    else:

        @wp.func
        def output_range(output: enclosure, X: box, admitted: interval) -> interval:
            return image(admitted)

    @wp.func(module="unique")
    def compose(P: enclosure, X: box, Y: interval):
        p = prepare(P.fixed, P.remainder, X.lower, X.upper, Y)
        fixed, top = evaluate(p)
        output = enclosure(fixed, top)
        return output, output_range(output, X, p.U)

    return compose

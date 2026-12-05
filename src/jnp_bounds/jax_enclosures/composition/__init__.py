"""JAX composition functions over offset boxes and optional admitted ranges."""

from functools import cache

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds import mixed_polynomials_arithmetic as ipoly
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.parts import parts, restore_storage
from jnp_bounds.jax_enclosures.composition.sharp_scalar import sharp_scalar as sharp_scalar
from jnp_bounds.types import (
    Interval,
    IntervalRep,
    MixedIntervalPolynomial,
    ScalarRadius,
    TaylorEnclosure,
)


def query_region(enclosure: TaylorEnclosure, region: IntervalRep) -> Interval:
    """Change query boxes [B,D] to coordinate-first [D,B,1,...]."""
    if (
        region.ndim != 2
        or not enclosure.data_shape
        or region.shape != (enclosure.data_shape[0], enclosure.dim)
    ):
        raise ValueError("Query regions must be [B,D] for coefficients [C,B,...]")
    lo, hi = ia.endpoints(region)
    shape = (enclosure.dim, region.shape[0]) + (1,) * (len(enclosure.data_shape) - 1)
    return Interval(jnp.moveaxis(lo, 1, 0).reshape(shape), jnp.moveaxis(hi, 1, 0).reshape(shape))


def generic(math, P, X, Y):
    p, native = math.prepare(P, X, Y)
    binding = math.binding
    inner = p.inner
    if 0 < P.degree < binding.degree and P.num_interval_coeffs == 0:
        # Substitution needs only the stored powers. The empty top inherits
        # the working representation selected for the region and elemental.
        inner = MixedIntervalPolynomial(P.real_coeffs, p.a[:0], dim=P.dim)
    poly = nodes.generic(math.enclose, native, p, binding.degree, inner)
    if p.normalized and binding.degree <= 3:
        poly = MixedIntervalPolynomial(
            nodes.fixed(native, p, binding.degree), poly.interval_coeffs,
            dim=poly.dim, basis=poly.basis,
        )
    return poly, p.U


def integer_power(math, P, X, Y):
    degree = math.binding.degree
    X = ia.convert(X, type(P.interval_coeffs))
    p = parts(P, X, Y, degree=degree)
    powered = ipoly.integer_power(P, math.params["exponent"])
    return ipoly.enclose_in_trust_region(powered, X, degree), p.U


def _path(math, p, native):
    fixed = nodes.fixed(native, p, 2)
    top = nodes.path(math.hooks.path, math.enclose, p, native, fixed)
    return fixed, top


def path(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=math.hooks.path.representation)
    fixed, top = _path(math, p, native)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def log(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=math.hooks.path.representation)
    fixed, top = _path(math, p, native)
    proposed = math.alternatives["centered"](p, native, fixed)
    top = nodes.select(top, proposed, region=p.weights)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def softplus_scalar(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=math.hooks.path.representation)
    fixed, top = _path(math, p, native)
    proposed = math.alternatives["softplus_scalar"](p, math.enclose, native)
    top = nodes.select(top, proposed, region=p.weights)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def softplus_convex(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=math.hooks.path.representation)
    fixed, top = _path(math, p, native)
    proposed = math.alternatives["softplus_convex"](p, native, top)
    top = nodes.select(top, proposed, region=p.weights)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def _centered(math, p, native):
    fixed = nodes.fixed(native, p, 2)
    top, valid = nodes.centered(math.hooks.centered(**math.params), p, native, fixed)
    return fixed, top, valid


def centered(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=Interval)
    fixed, top, _ = _centered(math, p, native)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def positive_power(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=Interval)
    fixed, top, valid = _centered(math, p, native)
    inverse = math.alternatives["inverse_map"](p, **math.params)
    curvature = math.alternatives["endpoint_curvature"](p, **math.params)
    top = nodes.select(top, nodes.mask(inverse, valid), nodes.mask(curvature, valid), region=p.weights)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def _reciprocal(math, p, native):
    fixed = nodes.fixed(native, p, 2)
    valid = math.hooks.reciprocal_valid(p, native, fixed, **math.params)
    return fixed, nodes.reciprocal(p, valid)


def reciprocal(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=Interval)
    fixed, top = _reciprocal(math, p, native)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def reciprocal_extrema(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True, representation=Interval)
    fixed, top = _reciprocal(math, p, native)
    proposed = math.alternatives["reciprocal_extrema"](p, native)
    top = nodes.select(top, proposed, region=p.weights)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


def cubic(math, P, X, Y):
    p, native = math.prepare(P, X, Y, specialized=True)
    fixed = nodes.fixed(native, p, 3)
    top = nodes.cubic(p, math.enclose, native)
    return MixedIntervalPolynomial(fixed, top, dim=p.inner.dim), p.U


class _Math:
    """Bind a provider's scalar helpers before tracing."""

    def __init__(self, binding):
        from jnp_bounds.primitives import catalog

        self.binding = binding
        self.hooks = binding.provider.jax.hooks
        self.enclose = catalog.jax_elemental(binding.provider, binding.params)
        self.params = dict(binding.params)
        self.native = jax.jit(lambda c: self.hooks.fixed(c, binding.degree, **self.params), inline=True)
        self.alternatives = dict(self.hooks.candidates)

    def prepare(self, P, X, Y, *, specialized=False, representation=None):
        if isinstance(P.interval_coeffs, ScalarRadius):
            representation = Interval
        p = parts(P, X, Y, degree=self.binding.degree, specialized=specialized, representation=representation)
        return p, self.native(p.c)


@cache
def bind(binding, implementation):
    math = _Math(binding)
    provider = binding.provider.jax

    def compose(
        P: TaylorEnclosure, X: IntervalRep, Y: IntervalRep | None
    ) -> tuple[TaylorEnclosure, IntervalRep]:
        storage = P.interval_coeffs
        poly, admitted = implementation(math, P, X, Y)
        poly = MixedIntervalPolynomial(
            poly.real_coeffs, restore_storage(poly.interval_coeffs, storage),
            dim=poly.dim, basis=poly.basis,
        )
        output_range = (
            nodes.image(provider, admitted, **math.params)
            if provider.value_range is not None
            else None
        )
        if output_range is None:
            output_range = parts(poly, X, None, degree=binding.degree).U
        return poly, output_range

    return compose

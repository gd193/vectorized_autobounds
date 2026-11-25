"""Execute a static composition graph using the JAX nodes."""

from functools import cache

import jax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.parts import parts, restore_storage
from jnp_bounds.primitives.composition import (
    supports_coefficient_layout,
    working_coefficient_layout,
)
from jnp_bounds.types import Interval, MixedIntervalPolynomial, ScalarRadius


@cache
def _bind(plan, provider):
    from jnp_bounds.primitives import catalog

    hooks = provider.jax.hooks
    enclose = catalog.jax_elemental(provider, plan.params)
    params = dict(plan.params)
    centered = hooks.centered(**params) if plan.base == "centered" else None
    registered = dict(hooks.candidates)
    candidates = tuple(registered[name] for name in plan.candidates)

    def native_at(c):
        return hooks.fixed(c, plan.degree, **params)

    # Compile the scalar JVPs together even when the caller is eager. Warp's
    # native helpers reproduce the GPU instructions of the compiled JVPs.
    native = jax.jit(native_at, inline=True)
    return provider.jax, hooks, enclose, params, centered, candidates, native


def _check_top_shape(top, expected, node):
    if not ia.is_interval(top) or top.shape != expected:
        raise ValueError(f"Composition node {node!r} returned the wrong top block dimensions")


def compose(plan, provider, inner, region, supplied_range, *, image):
    """Return the assembled polynomial and optional image of its admitted range."""
    assert (plan.primitive, plan.provider) == (provider.primitive, provider.id)
    assert plan.supplied_range == (supplied_range is not None)
    assert plan.image == (image and provider.jax.value_range is not None)
    implementation, hooks, enclose, params, centered, candidates, native_at = _bind(plan, provider)
    # Match the Warp reader's endpoint arithmetic before reducing radii
    # across features. Reducing radii during the graph widens intermediate boxes.
    prepared = parts(
        inner,
        region,
        supplied_range,
        degree=plan.degree,
        transfer=plan.base,
        representation=(
            Interval
            if isinstance(inner.interval_coeffs, ScalarRadius)
            or plan.base in ("centered", "reciprocal")
            else hooks.path.representation
            if plan.base == "path"
            else None
        ),
    )
    native = native_at(prepared.c)
    storage = inner.interval_coeffs
    if plan.base == "generic":
        poly = nodes.generic(enclose, native, prepared, plan.degree)
        if poly.dim != plan.dim:
            raise ValueError("Generic composition returned the wrong polynomial dimension")
        real = poly.real_coeffs
        target = working_coefficient_layout(plan.dim, plan.degree)
        if plan.degree <= 3 and supports_coefficient_layout(plan.stored, target):
            real = nodes.fixed(native, prepared, plan.degree)
        poly = MixedIntervalPolynomial(
            real,
            restore_storage(poly.interval_coeffs, storage),
            dim=poly.dim,
            basis=poly.basis,
        )
    else:
        real = nodes.fixed(native, prepared, plan.degree)
        valid = None
        match plan.base:
            case "path":
                top = nodes.path(hooks.path, enclose, prepared, native, real)
            case "centered":
                top, valid = nodes.centered(centered, prepared, native, real)
            case "reciprocal":
                top = nodes.reciprocal(
                    prepared, hooks.reciprocal_valid(prepared, native, real, **params)
                )
            case "cubic":
                top = hooks.cubic(prepared, enclose, native)
        expected = prepared.a.shape
        _check_top_shape(top, expected, plan.base)
        boxes = tuple(body(prepared, enclose, native, real, top, **params) for body in candidates)
        for name, box in zip(plan.candidates, boxes, strict=True):
            _check_top_shape(box, expected, name)
        if valid is not None:
            # A centered candidate shares the base's admitted curvature domain.
            boxes = tuple(nodes.mask(box, valid) for box in boxes)
        top = nodes.select(top, *boxes, region=prepared.weights)
        top = restore_storage(top, storage)
        poly = MixedIntervalPolynomial.create(real, top, dim=plan.dim)
    image = nodes.image(implementation, prepared.U, **params) if plan.image else None
    return poly, image

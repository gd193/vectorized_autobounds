"""Execute a static composition graph using the JAX nodes."""

from functools import cache

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.parts import parts, restore_storage
from jnp_bounds.types import MixedIntervalPolynomial, ScalarRadius


@cache
def _bind(plan, provider):
    from jnp_bounds.primitives import catalog

    hooks = provider.jax.hooks
    enclose = catalog.jax_elemental(provider, plan.params)
    params = dict(plan.params)
    centered = hooks.centered(**params) if plan.base == "centered" else None
    registered = dict(hooks.candidates)
    candidates = tuple(registered[name] for name in plan.candidates)
    return provider.jax, hooks, enclose, params, centered, candidates


def _check_top_shape(top, expected, node):
    if not ia.is_interval(top) or top.shape != expected:
        raise ValueError(f"Composition node {node!r} returned the wrong top block dimensions")


def compose(plan, provider, inner, region, supplied_range, *, image):
    """Return the assembled polynomial and optional image of its admitted range."""
    assert (plan.primitive, plan.provider) == (provider.primitive, provider.id)
    assert plan.supplied_range == (supplied_range is not None)
    assert plan.image == (image and provider.jax.value_range is not None)
    implementation, hooks, enclose, params, centered, candidates = _bind(plan, provider)
    prepared = parts(
        inner,
        region,
        supplied_range,
        degree=plan.degree,
        transfer=plan.base,
        endpoints=plan.layout == "padded",
    )
    native = hooks.fixed(prepared.c, plan.degree, **params)
    storage = inner.interval_coeffs
    if plan.base == "generic":
        poly = nodes.generic(enclose, native, prepared, plan.degree)
        if poly.dim != plan.dim:
            raise ValueError("Generic composition returned the wrong polynomial dimension")
        if isinstance(storage, ScalarRadius):
            top = ia.scalar_radius_compact(
                poly.interval_coeffs, vector_axis=-1 if poly.data_shape else None
            )
            poly = MixedIntervalPolynomial(poly.real_coeffs, top, dim=poly.dim, basis=poly.basis)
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
        if plan.pack_output:
            top = restore_storage(top, storage)
            boxes = tuple(restore_storage(box, storage) for box in boxes)
        top = nodes.select(top, *boxes, region=prepared.weights)
        if plan.pack_output or plan.layout == "padded":
            # A lane-wise selection can expand a shared radius.
            top = restore_storage(top, storage)
        poly = MixedIntervalPolynomial.create(real, top, dim=plan.dim)
    image = nodes.image(implementation, prepared.U, **params) if plan.image else None
    return poly, image

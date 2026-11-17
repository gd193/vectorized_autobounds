"""Bind catalog providers' Warp implementations to device functions, once each."""

from dataclasses import replace
from functools import cache

import warp as wp

from jnp_bounds.primitives import catalog

from .protocols import CompositionFunctions


@cache
def _bind_enclosure(
    provider: catalog.Provider, dtype: type, degree: int, params: catalog.Params = ()
) -> wp.Function:
    spec = catalog.warp_implementation(provider).spec(degree)
    if spec is None:
        raise NotImplementedError(f"{provider.id} does not support degree {degree}")
    if dtype not in spec.dtypes:
        raise NotImplementedError(f"{provider.id} degree {degree} does not support dtype {dtype}")
    if set(spec.params) != catalog.param_names(params):
        raise NotImplementedError(
            f"{provider.id} degree {degree} takes parameters {sorted(spec.params)}, "
            f"got {sorted(catalog.param_names(params))}"
        )
    return spec.factory(dtype, **dict(params))


def get_enclosure(
    primitive: str,
    dtype: type,
    degree: int,
    provider: str | None = None,
    params: catalog.Params = (),
) -> wp.Function:
    return _bind_enclosure(catalog.get(primitive, provider), dtype, degree, params)


@cache
def _bind_composition(
    provider: catalog.Provider,
    dtype: type,
    dim: int,
    degree: int,
    algorithm: str,
    params: catalog.Params = (),
) -> CompositionFunctions:
    spec = catalog.warp_implementation(provider).algorithm(algorithm)
    if spec is None:
        raise NotImplementedError(f"{provider.id} has no composition algorithm {algorithm!r}")
    if not spec.supports(dtype, dim, degree, catalog.param_names(params)):
        raise NotImplementedError(
            f"{provider.id}/{algorithm} has no degree-{degree} composition in {dim}D for dtype "
            f"{dtype} with parameters {sorted(catalog.param_names(params))}"
        )
    enclose = _bind_enclosure(provider, dtype, degree, params)
    needed = {name: value for name, value in params if name in spec.params}
    result = spec.factory(dtype, dim, degree, enclose, **needed)
    if result.enclose is not enclose:
        raise ValueError(f"{provider.id} composition binds a different enclosure factory")
    image = catalog.warp_implementation(provider).value_range
    bound_image = image(dtype, **dict(params)) if image else None
    return replace(result, value_range=bound_image) if bound_image is not None else result


def resolve_composition(
    primitive: str,
    dtype: type,
    dim: int,
    degree: int,
    algorithm: str,
    provider: str | None = None,
    params: catalog.Params = (),
) -> CompositionFunctions:
    return _bind_composition(
        catalog.get(primitive, provider), dtype, dim, degree, algorithm, params
    )

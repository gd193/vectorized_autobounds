"""Bind catalog providers' Warp implementations to device functions, once each."""

from functools import cache

import warp as wp

from jnp_bounds.primitives import catalog

from .protocols import as_warp_dtype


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
    return _bind_enclosure(
        catalog.get(primitive, provider), as_warp_dtype(dtype), int(degree), tuple(sorted(params))
    )

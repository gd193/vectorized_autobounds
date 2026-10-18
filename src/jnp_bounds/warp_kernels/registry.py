"""Static provider registry, independent of numeric function IDs."""

from functools import cache

import warp as wp

from .primitives.cos import provider as cos_provider
from .primitives.exp import provider as exp_provider
from .primitives.sigmoid import provider as sigmoid_provider
from .primitives.sin import provider as sin_provider
from .primitives.softplus import provider as softplus_provider
from .primitives.tanh import provider as tanh_provider
from .protocols import CompositionAlgorithm, CompositionFunctions, EnclosureProvider

_PROVIDERS: dict[str, EnclosureProvider] = {}
_DEFAULTS: dict[str, str] = {}


def register_provider(provider: EnclosureProvider, *, default: bool = False) -> None:
    """Register before construction; replacement would invalidate cached bindings."""
    if provider.id in _PROVIDERS:
        raise ValueError(f"Enclosure provider already registered: {provider.id}")
    degrees = [spec.degree for spec in provider.enclosures]
    if not degrees or len(degrees) != len(set(degrees)) or any(d < 1 for d in degrees):
        raise ValueError("Enclosure factories require distinct positive degrees")
    if any(not spec.dtypes for spec in provider.enclosures):
        raise ValueError("Enclosure specifications require supported dtypes")
    algorithms = [algorithm.id for algorithm in provider.compositions]
    if len(algorithms) != len(set(algorithms)):
        raise ValueError("Composition algorithms must be distinct")
    scalar_types = {spec.degree: spec.dtypes for spec in provider.enclosures}
    for algorithm in provider.compositions:
        if not algorithm.capabilities:
            raise ValueError("Composition algorithms require explicit capabilities")
        coordinates = set()
        for row in algorithm.capabilities:
            if row.degree not in scalar_types or not row.dimensions or not row.dtypes:
                raise ValueError(
                    "Composition capability requires an available degree/dimensions/dtypes"
                )
            for dim in row.dimensions:
                for dtype in row.dtypes:
                    key = (row.degree, dim, dtype)
                    if dim < 1 or dtype not in scalar_types[row.degree] or key in coordinates:
                        raise ValueError("Invalid or overlapping composition capability")
                    coordinates.add(key)
    if default and provider.primitive in _DEFAULTS:
        raise ValueError(f"Default provider already registered for {provider.primitive}")
    _PROVIDERS[provider.id] = provider
    if default:
        _DEFAULTS[provider.primitive] = provider.id


def get_provider(primitive: str, provider: str | None = None) -> EnclosureProvider:
    try:
        result = _PROVIDERS[provider if provider is not None else _DEFAULTS[primitive]]
    except KeyError:
        raise NotImplementedError(f"No Warp enclosure provider for {primitive!r}") from None
    if result.primitive != primitive:
        raise ValueError(f"Provider {result.id!r} belongs to {result.primitive!r}")
    return result


def get_algorithm(provider: EnclosureProvider, algorithm: str) -> CompositionAlgorithm:
    for spec in provider.compositions:
        if spec.id == algorithm:
            return spec
    raise NotImplementedError(f"{provider.id} has no composition algorithm {algorithm!r}")


@cache
def _bind_enclosure(provider: EnclosureProvider, dtype: type, degree: int) -> wp.Function:
    for spec in provider.enclosures:
        if spec.degree == degree:
            if dtype not in spec.dtypes:
                raise NotImplementedError(
                    f"{provider.id} degree {degree} does not support dtype {dtype}"
                )
            return spec.factory(dtype)
    raise NotImplementedError(f"{provider.id} does not support degree {degree}")


def get_enclosure(
    primitive: str, dtype: type, degree: int, provider: str | None = None
) -> wp.Function:
    return _bind_enclosure(get_provider(primitive, provider), dtype, degree)


@cache
def _bind_composition(
    provider: EnclosureProvider, dtype: type, dim: int, degree: int, algorithm: str
) -> CompositionFunctions:
    spec = get_algorithm(provider, algorithm)
    if not spec.supports(dtype, dim, degree):
        raise NotImplementedError(
            f"{provider.id}/{algorithm} has no degree-{degree} composition in {dim}D for dtype {dtype}"
        )
    enclose = _bind_enclosure(provider, dtype, degree)
    result = spec.factory(dtype, dim, degree, enclose)
    if result.enclose is not enclose:
        raise ValueError(f"{provider.id} composition binds a different enclosure factory")
    return result


def resolve_composition(
    primitive: str,
    dtype: type,
    dim: int,
    degree: int,
    algorithm: str,
    provider: str | None = None,
) -> CompositionFunctions:
    return _bind_composition(get_provider(primitive, provider), dtype, dim, degree, algorithm)


register_provider(softplus_provider(), default=True)
register_provider(exp_provider(), default=True)
register_provider(tanh_provider(), default=True)
register_provider(sigmoid_provider(), default=True)
register_provider(sin_provider(), default=True)
register_provider(cos_provider(), default=True)

"""JAX composition registration and static capability resolution."""

from types import MappingProxyType

import numpy as np

from jnp_bounds.jax_enclosures.primitives.cos.composition import COMPOSITION as _COS
from jnp_bounds.jax_enclosures.primitives.sin.composition import COMPOSITION as _SIN
from jnp_bounds.jax_enclosures.primitives.softplus.composition import COMPOSITION as _SOFTPLUS
from jnp_bounds.jax_enclosures.protocols import ANY_DIMENSION, CompositionSpec

_compositions: dict[tuple[str, str], CompositionSpec] = {}
COMPOSITIONS = MappingProxyType(_compositions)


def register_composition(spec: CompositionSpec) -> None:
    """Register a JAX algorithm at setup time; replacement is never implicit."""
    key = (spec.primitive, spec.algorithm)
    if key in _compositions:
        raise ValueError(f"Duplicate JAX composition: {key}")
    _compositions[key] = spec


for _spec in (_SOFTPLUS, _SIN, _COS):
    register_composition(_spec)


def resolve_composition(primitive, algorithm, *, degree, dim, dtype):
    """Select a composer before tracing; None selects standard polynomial arithmetic."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TypeError("Composition degree must be an integer")
    if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)):
        raise TypeError("Requested composition dimension must be a positive integer")
    if degree < 0 or dim < 1:
        raise ValueError("Composition requires a nonnegative degree and positive dimension")
    spec = COMPOSITIONS.get((primitive, algorithm))
    if spec is None or np.dtype(dtype) not in spec.dtypes:
        return None
    if not any(
        degree == d and (n is ANY_DIMENSION or dim == n) for d, n in spec.degrees_and_dimensions
    ):
        return None
    from functools import partial

    return partial(spec.compose, degree=degree, dim=dim)

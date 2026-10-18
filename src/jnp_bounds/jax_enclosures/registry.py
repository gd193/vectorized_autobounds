"""JAX provider registration at Python setup boundaries, before tracing."""

from types import MappingProxyType

import numpy as np

from jnp_bounds.jax_enclosures.primitives.cos import ENCLOSURES as _COS
from jnp_bounds.jax_enclosures.primitives.exp import ENCLOSURES as _EXP
from jnp_bounds.jax_enclosures.primitives.sigmoid import ENCLOSURES as _SIGMOID
from jnp_bounds.jax_enclosures.primitives.sin import ENCLOSURES as _SIN
from jnp_bounds.jax_enclosures.primitives.softplus import ENCLOSURES as _SOFTPLUS
from jnp_bounds.jax_enclosures.primitives.tanh import ENCLOSURES as _TANH
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec

_entries: dict[tuple[str, int, np.dtype, str], EnclosureSpec] = {}
_defaults: dict[tuple[str, int, np.dtype], str] = {}
ENCLOSURES = MappingProxyType(_entries)


def register_enclosure(spec: EnclosureSpec, *, default: bool = True) -> None:
    """Register immutable capabilities before tracing; existing entries cannot change."""
    keys = tuple(
        (spec.primitive, spec.degree, np.dtype(dtype), spec.provider) for dtype in spec.dtypes
    )
    if len(set(keys)) != len(keys) or any(key in _entries for key in keys):
        raise ValueError(f"Duplicate JAX enclosure provider {spec.primitive}/{spec.provider}")
    if default and any(key[:3] in _defaults for key in keys):
        raise ValueError(f"Default JAX enclosure already registered for {spec.primitive}")
    for key in keys:
        _entries[key] = spec
        if default:
            _defaults[key[:3]] = spec.provider


for _spec in (*_SOFTPLUS, *_TANH, *_SIGMOID, *_EXP, *_SIN, *_COS):
    register_enclosure(_spec)


def has_primitive(primitive: str) -> bool:
    """Whether a primitive has migrated, independently of degree/dtype support."""
    return any(key[0] == primitive for key in ENCLOSURES)


def resolve(
    primitive: str, degree: int, dtype: np.dtype, provider: str | None = None
) -> EnclosureSpec:
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TypeError("Scalar enclosure degree must be an integer")
    key = (primitive, degree, np.dtype(dtype))
    selected = _defaults.get(key) if provider is None else provider
    try:
        return ENCLOSURES[(*key, selected)]
    except KeyError:
        raise NotImplementedError(
            f"No JAX scalar enclosure for {key}, provider={selected!r}"
        ) from None

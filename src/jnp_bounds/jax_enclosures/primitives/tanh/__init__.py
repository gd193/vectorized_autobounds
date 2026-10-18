"""Stable scalar tanh enclosures for JAX."""

import numpy as np

from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import degree1, degree2, degree3
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec
from jnp_bounds.primitive_registry import bind_provider

_FLOATS = (np.dtype("float32"), np.dtype("float64"))
ENCLOSURES = (
    EnclosureSpec("tanh", 1, _FLOATS, degree1, provider="tanh"),
    EnclosureSpec("tanh", 2, _FLOATS, degree2, provider="tanh"),
    EnclosureSpec("tanh", 3, _FLOATS, degree3, provider="tanh"),
)


def tanh_enclosure(center, region, degree):
    """Construct tanh on an absolute region using its explicit provider."""
    from jnp_bounds.jax_enclosures.api import get_enclosure

    return get_enclosure("tanh", degree, dtype=center.dtype)(center, region)


bind_provider(tanh_enclosure, "tanh", jax_provider="tanh", warp_provider="tanh")

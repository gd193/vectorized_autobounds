"""Stable scalar sin enclosures for JAX."""

import numpy as np

from jnp_bounds.jax_enclosures.primitives.sin.enclosures import degree1, degree2
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec
from jnp_bounds.primitive_registry import bind_provider

_FLOATS = (np.dtype("float32"), np.dtype("float64"))
ENCLOSURES = (
    EnclosureSpec("sin", 1, _FLOATS, degree1, provider="sin"),
    EnclosureSpec("sin", 2, _FLOATS, degree2, provider="sin"),
)


def sin_enclosure(center, region, degree):
    """Construct sin on an absolute region using its explicit provider."""
    from jnp_bounds.jax_enclosures.api import get_enclosure

    return get_enclosure("sin", degree, dtype=center.dtype)(center, region)


bind_provider(sin_enclosure, "sin", jax_provider="sin", warp_provider="sin")

"""Stable scalar Softplus enclosures for JAX."""

import numpy as np

from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import (
    degree0,
    degree1,
    degree2,
    degree3,
)
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec
from jnp_bounds.primitive_registry import bind_provider

_FLOATS = (np.dtype("float32"), np.dtype("float64"))
ENCLOSURES = (
    EnclosureSpec("softplus", 0, _FLOATS, degree0, provider="softplus"),
    EnclosureSpec("softplus", 1, _FLOATS, degree1, provider="softplus"),
    EnclosureSpec("softplus", 2, _FLOATS, degree2, provider="softplus"),
    EnclosureSpec("softplus", 3, _FLOATS, degree3, provider="softplus"),
)


def softplus_enclosure(center, region, degree):
    """Construct Softplus on an absolute region using its explicit provider."""
    from jnp_bounds.jax_enclosures.api import get_enclosure

    return get_enclosure("softplus", degree, dtype=center.dtype)(center, region)


bind_provider(
    softplus_enclosure, "softplus", jax_provider="softplus", warp_provider="softplus/stable"
)

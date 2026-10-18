"""Stable scalar cos enclosures for JAX."""

import numpy as np

from jnp_bounds.jax_enclosures.primitives.cos.enclosures import degree1, degree2
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec
from jnp_bounds.primitive_registry import bind_provider

_FLOATS = (np.dtype("float32"), np.dtype("float64"))
ENCLOSURES = (
    EnclosureSpec("cos", 1, _FLOATS, degree1, provider="cos"),
    EnclosureSpec("cos", 2, _FLOATS, degree2, provider="cos"),
)


def cos_enclosure(center, region, degree):
    """Construct cos on an absolute region using its explicit provider."""
    from jnp_bounds.jax_enclosures.api import get_enclosure

    return get_enclosure("cos", degree, dtype=center.dtype)(center, region)


bind_provider(cos_enclosure, "cos", jax_provider="cos", warp_provider="cos")

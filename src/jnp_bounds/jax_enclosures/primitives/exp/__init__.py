"""Stable scalar exp enclosures for JAX."""

import numpy as np

from jnp_bounds.jax_enclosures.primitives.exp.enclosures import degree1, degree2, degree3
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec
from jnp_bounds.primitive_registry import bind_provider

_FLOATS = (np.dtype("float32"), np.dtype("float64"))
ENCLOSURES = (
    EnclosureSpec("exp", 1, _FLOATS, degree1, provider="exp"),
    EnclosureSpec("exp", 2, _FLOATS, degree2, provider="exp"),
    EnclosureSpec("exp", 3, _FLOATS, degree3, provider="exp"),
)


def exp_enclosure(center, region, degree):
    """Construct exp on an absolute region using its explicit provider."""
    from jnp_bounds.jax_enclosures.api import get_enclosure

    return get_enclosure("exp", degree, dtype=center.dtype)(center, region)


bind_provider(exp_enclosure, "exp", jax_provider="exp", warp_provider="exp")

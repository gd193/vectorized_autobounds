"""Stable scalar sigmoid enclosures for JAX, via tanh at halved arguments."""

import numpy as np

from jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures import degree1, degree2, degree3
from jnp_bounds.jax_enclosures.protocols import EnclosureSpec
from jnp_bounds.primitive_registry import bind_provider

_FLOATS = (np.dtype("float32"), np.dtype("float64"))
ENCLOSURES = (
    EnclosureSpec("sigmoid", 1, _FLOATS, degree1, provider="sigmoid"),
    EnclosureSpec("sigmoid", 2, _FLOATS, degree2, provider="sigmoid"),
    EnclosureSpec("sigmoid", 3, _FLOATS, degree3, provider="sigmoid"),
)


def sigmoid_enclosure(center, region, degree):
    """Construct sigmoid on an absolute region using its explicit provider."""
    from jnp_bounds.jax_enclosures.api import get_enclosure

    return get_enclosure("sigmoid", degree, dtype=center.dtype)(center, region)


bind_provider(sigmoid_enclosure, "sigmoid", jax_provider="sigmoid", warp_provider="sigmoid")

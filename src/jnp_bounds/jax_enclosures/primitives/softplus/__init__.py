"""Stable scalar Softplus enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives.softplus.composition import COMPOSITIONS
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import (
    SPECS,
    degree0,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(JaxEnclosureSpec(0, degree0), *SPECS),
    compositions=COMPOSITIONS,
)

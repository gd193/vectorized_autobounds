"""Stable scalar exp enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives.exp.enclosures import SPECS
from jnp_bounds.jax_enclosures.protocols import JaxImplementation

IMPLEMENTATION = JaxImplementation(enclosures=SPECS)

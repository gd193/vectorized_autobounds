"""Stable scalar tanh enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import (
    SPECS,
    tanh_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    compositions=quadratic_compositions(tanh_derivative_range),
)

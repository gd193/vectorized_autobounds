"""Stable scalar sigmoid enclosures for JAX, via tanh at halved arguments."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures import (
    SPECS,
    sigmoid_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    compositions=quadratic_compositions(sigmoid_derivative_range),
)

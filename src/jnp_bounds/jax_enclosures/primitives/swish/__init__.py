"""Stable scalar swish (SiLU) enclosures for JAX, via sigmoid remainder ratios."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.swish.enclosures import (
    SPECS,
    swish_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    compositions=quadratic_compositions(swish_derivative_range, gate_derivative_upper=0.25),
)

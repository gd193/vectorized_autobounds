"""Stable scalar sin enclosures for JAX."""

import functools

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.sin.enclosures import (
    sincos_derivative_range,
    sincos_specs,
)
from jnp_bounds.jax_enclosures.protocols import JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=sincos_specs(0),
    compositions=quadratic_compositions(functools.partial(sincos_derivative_range, 0)),
)

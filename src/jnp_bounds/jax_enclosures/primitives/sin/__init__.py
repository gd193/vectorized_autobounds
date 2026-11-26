"""Stable scalar sin enclosures for JAX."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.sin.enclosures import (
    sincos_derivative_range,
    sincos_specs,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=sincos_specs(0),
    hooks=CompositionHooks(
        partial(native_coefficients, jnp.sin),
        path=derivative_path(partial(sincos_derivative_range, 0)),
    ),
)

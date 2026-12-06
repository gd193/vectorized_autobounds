"""Stable scalar sigmoid enclosures for JAX, via tanh at halved arguments."""

from functools import partial

import jax

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.primitives._scalar import endpoint_image, native_coefficients
from jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures import (
    SPECS,
    sigmoid_derivative_range,
)
from jnp_bounds.jax_enclosures.primitives.sigmoid.stationary import stationary
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.sigmoid),
        path=derivative_path(sigmoid_derivative_range),
        stationary=stationary,
    ),
    value_range=partial(endpoint_image, jax.nn.sigmoid),
)

"""Stable scalar tanh enclosures for JAX."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.primitives._scalar import endpoint_image, native_coefficients
from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import (
    SPECS,
    tanh_derivative_range,
)
from jnp_bounds.jax_enclosures.primitives.tanh.stationary import stationary
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jnp.tanh),
        path=derivative_path(tanh_derivative_range),
        # tanh(y) = 2 sigmoid(2y) - 1. The translation drops out of the quotient.
        stationary=partial(stationary, argument_scale=2, image_scale=2),
    ),
    value_range=partial(endpoint_image, jnp.tanh),
)

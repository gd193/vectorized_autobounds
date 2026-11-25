"""Stable scalar swish (SiLU) enclosures for JAX, via sigmoid remainder ratios."""

from functools import partial

import jax

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.swish.enclosures import (
    SPECS,
    swish_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.silu),
        path=derivative_path(swish_derivative_range, gate_derivative_upper=0.25),
    ),
)

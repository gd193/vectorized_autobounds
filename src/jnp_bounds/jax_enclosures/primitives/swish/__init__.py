"""Stable scalar swish (SiLU) enclosures for JAX, via sigmoid remainder ratios."""

from functools import partial

import jax

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.primitives._scalar import image_with_minimum, native_coefficients
from jnp_bounds.jax_enclosures.primitives.swish.enclosures import (
    SPECS,
    _sigmoid_bounds,
    swish_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation
from jnp_bounds.primitive_constants.swish import _SWISH_MINIMUM


def _value_range(region):
    return image_with_minimum(
        lambda y: ia.multiply(_sigmoid_bounds(y, y), y), region, _SWISH_MINIMUM
    )


IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.silu),
        path=derivative_path(swish_derivative_range, gate_derivative_upper=0.25),
    ),
    value_range=_value_range,
)

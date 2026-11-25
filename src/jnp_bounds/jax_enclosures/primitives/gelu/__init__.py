"""Stable scalar exact-GELU enclosures for JAX, via Gaussian-CDF remainder ratios."""

from functools import partial

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.gelu.enclosures import (
    SPECS,
    _native,
    gelu_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation
from jnp_bounds.primitive_constants.gelu import _GELU_HESSIAN_PEAK

# The stored density maximum rounds above 1/sqrt(2*pi) in f32/f64.
IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, _native),
        path=derivative_path(gelu_derivative_range, gate_derivative_upper=_GELU_HESSIAN_PEAK),
    ),
)

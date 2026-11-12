"""Stable scalar exact-GELU enclosures for JAX, via Gaussian-CDF remainder ratios."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.gelu.enclosures import (
    SPECS,
    gelu_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxImplementation
from jnp_bounds.primitive_constants.gelu import _GELU_HESSIAN_PEAK

# The stored density maximum rounds above 1/sqrt(2*pi) in f32/f64.
IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    compositions=quadratic_compositions(
        gelu_derivative_range, gate_derivative_upper=_GELU_HESSIAN_PEAK
    ),
)

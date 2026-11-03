"""Stable scalar exact-GELU enclosures for JAX, via Gaussian-CDF remainder ratios."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.gelu.enclosures import (
    degree1,
    degree2,
    degree3,
    gelu_cubic_ratio_bounds,
    gelu_derivative_range,
    gelu_linear_ratio_bounds,
    gelu_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation
from jnp_bounds.primitive_constants.gelu import _GELU_HESSIAN_PEAK

# The stored density maximum rounds above 1/sqrt(2*pi) in f32/f64.
IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=gelu_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=gelu_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=gelu_cubic_ratio_bounds),
    ),
    compositions=quadratic_compositions(
        gelu_derivative_range, gate_derivative_upper=_GELU_HESSIAN_PEAK
    ),
)

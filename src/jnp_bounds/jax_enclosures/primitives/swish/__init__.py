"""Stable scalar swish (SiLU) enclosures for JAX, via sigmoid remainder ratios."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.swish.enclosures import (
    degree1,
    degree2,
    degree3,
    swish_cubic_ratio_bounds,
    swish_derivative_range,
    swish_linear_ratio_bounds,
    swish_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=swish_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=swish_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=swish_cubic_ratio_bounds),
    ),
    compositions=quadratic_compositions(swish_derivative_range, gate_derivative_upper=0.25),
)

"""Stable scalar tanh enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import (
    degree1,
    degree2,
    degree3,
    tanh_cubic_ratio_bounds,
    tanh_derivative_range,
    tanh_linear_ratio_bounds,
    tanh_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=tanh_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=tanh_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=tanh_cubic_ratio_bounds),
    ),
    compositions=quadratic_compositions(tanh_derivative_range),
)

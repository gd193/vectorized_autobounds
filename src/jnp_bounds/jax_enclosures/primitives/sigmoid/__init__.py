"""Stable scalar sigmoid enclosures for JAX, via tanh at halved arguments."""

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures import (
    degree1,
    degree2,
    degree3,
    sigmoid_cubic_ratio_bounds,
    sigmoid_derivative_range,
    sigmoid_linear_ratio_bounds,
    sigmoid_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=sigmoid_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=sigmoid_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=sigmoid_cubic_ratio_bounds),
    ),
    compositions=quadratic_compositions(sigmoid_derivative_range),
)

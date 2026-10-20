"""Stable scalar exp enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives.exp.enclosures import (
    degree1,
    degree2,
    degree3,
    exp_cubic_ratio_bounds,
    exp_linear_ratio_bounds,
    exp_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=exp_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=exp_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=exp_cubic_ratio_bounds),
    ),
)

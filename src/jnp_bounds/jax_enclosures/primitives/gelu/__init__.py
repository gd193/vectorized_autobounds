"""Stable scalar exact-GELU enclosures for JAX, via Gaussian-CDF remainder ratios."""

from jnp_bounds.jax_enclosures.primitives.gelu.enclosures import (
    degree1,
    degree2,
    degree3,
    gelu_cubic_ratio_bounds,
    gelu_linear_ratio_bounds,
    gelu_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=gelu_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=gelu_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=gelu_cubic_ratio_bounds),
    ),
)

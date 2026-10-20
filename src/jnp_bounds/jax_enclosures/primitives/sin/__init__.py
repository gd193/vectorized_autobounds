"""Stable scalar sin enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives.sin.composition import COMPOSITION
from jnp_bounds.jax_enclosures.primitives.sin.enclosures import (
    degree1,
    degree2,
    sin_linear_ratio_bounds,
    sin_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=sin_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=sin_ratio_bounds),
    ),
    compositions=(COMPOSITION,),
)

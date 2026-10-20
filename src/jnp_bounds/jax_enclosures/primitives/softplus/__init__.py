"""Stable scalar Softplus enclosures for JAX."""

from jnp_bounds.jax_enclosures.primitives.softplus.composition import COMPOSITION
from jnp_bounds.jax_enclosures.primitives.softplus.enclosures import (
    degree0,
    degree1,
    degree2,
    degree3,
    softplus_cubic_ratio_bounds,
    softplus_linear_ratio_bounds,
    softplus_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(0, degree0),
        JaxEnclosureSpec(1, degree1, ratio=softplus_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=softplus_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=softplus_cubic_ratio_bounds),
    ),
    compositions=(COMPOSITION,),
)

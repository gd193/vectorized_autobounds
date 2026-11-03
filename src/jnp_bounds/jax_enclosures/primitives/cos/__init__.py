"""Stable scalar cos enclosures for JAX."""

import functools

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.cos.enclosures import (
    cos_cubic_ratio_bounds,
    cos_linear_ratio_bounds,
    cos_ratio_bounds,
    degree1,
    degree2,
    degree3,
)
from jnp_bounds.jax_enclosures.primitives.sin.enclosures import sincos_derivative_range
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=cos_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=cos_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=cos_cubic_ratio_bounds),
    ),
    compositions=quadratic_compositions(functools.partial(sincos_derivative_range, 1)),
)

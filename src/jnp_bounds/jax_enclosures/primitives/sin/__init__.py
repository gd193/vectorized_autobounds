"""Stable scalar sin enclosures for JAX."""

import functools

from jnp_bounds.jax_enclosures.primitives._composition import quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.sin.enclosures import (
    degree1,
    degree2,
    degree3,
    sin_cubic_ratio_bounds,
    sin_linear_ratio_bounds,
    sin_ratio_bounds,
    sincos_derivative_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=sin_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=sin_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=sin_cubic_ratio_bounds),
    ),
    compositions=quadratic_compositions(functools.partial(sincos_derivative_range, 0)),
)

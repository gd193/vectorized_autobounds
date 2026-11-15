"""Stable scalar log enclosures for JAX, on the positive real axis."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.primitives._composition import monotone_quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.log.enclosures import (
    degree1,
    degree2,
    degree3,
    log_coefficient_bounds,
    log_cubic_ratio_bounds,
    log_linear_ratio_bounds,
    log_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec, JaxImplementation

IMPLEMENTATION = JaxImplementation(
    value_range=value_range,
    compositions=monotone_quadratic_compositions(
        jnp.log, log_coefficient_bounds, log_linear_ratio_bounds, positive_domain=True
    ),
    enclosures=(
        JaxEnclosureSpec(1, degree1, ratio=log_linear_ratio_bounds),
        JaxEnclosureSpec(2, degree2, ratio=log_ratio_bounds),
        JaxEnclosureSpec(3, degree3, ratio=log_cubic_ratio_bounds),
    ),
)

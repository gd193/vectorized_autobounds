"""Stable scalar exp enclosures for JAX."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.primitives._composition import monotone_quadratic_compositions
from jnp_bounds.jax_enclosures.primitives.exp.enclosures import (
    SPECS,
    exp_coefficient_bounds,
    exp_linear_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import JaxImplementation

IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    value_range=value_range,
    compositions=monotone_quadratic_compositions(
        jnp.exp, exp_coefficient_bounds, exp_linear_ratio_bounds
    ),
)

"""Stable scalar exp enclosures for JAX."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import (
    monotone_path,
)
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.exp.enclosures import (
    SPECS,
    exp_coefficient_bounds,
    exp_linear_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.primitives.exp.stationary import stationary
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation


def _slope(V, U, *, like):
    left = exp_linear_ratio_bounds(V.lower, U.lower)
    right = exp_linear_ratio_bounds(V.upper, U.upper)
    return ia.from_endpoints(left.lower, right.upper, like=like)


def _domain_valid(V, U):
    return True


IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jnp.exp),
        stationary=stationary,
        path=monotone_path(exp_coefficient_bounds, _slope, _domain_valid),
    ),
    value_range=value_range,
)

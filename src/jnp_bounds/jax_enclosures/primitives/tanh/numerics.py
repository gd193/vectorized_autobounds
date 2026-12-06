"""Unpadded tanh ratio terms shared with sigmoid composition."""

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.primitives._numerics import _horner
from jnp_bounds.primitive_constants.tanh import _series


def series_terms(t):
    """Return P, A=(tanh(t)-t)/t², and G=tanh(t)/t in the series region."""
    p = _horner(_series(t.dtype), t * t)
    a = t * p
    return p, a, 1 + t * a


def change_parts(center, endpoint, t, center_exp):
    """Return signed numerator, tail weight and denominator of half the tanh change."""
    endpoint_exp = jnp.exp(-2 * jnp.abs(endpoint))
    same_tail = (center <= 0) == (endpoint <= 0)
    weight = jnp.where(same_tail, jnp.maximum(center_exp, endpoint_exp), 1)
    numerator = jnp.copysign(-jnp.expm1(-2 * jnp.abs(t)), t)
    return numerator, weight, (1 + endpoint_exp) * (1 + center_exp)

"""Stable scalar exp enclosures for JAX."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition import nodes
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks
from jnp_bounds.jax_enclosures.primitives._scalar import native_coefficients
from jnp_bounds.jax_enclosures.primitives.exp.enclosures import (
    SPECS,
    exp_coefficient_bounds,
    exp_linear_ratio_bounds,
    value_range,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation


def _slope(V, U, *, like):
    left = exp_linear_ratio_bounds(V.lower, U.lower)
    right = exp_linear_ratio_bounds(V.upper, U.upper)
    return ia.from_endpoints(left.lower, right.upper, like=like)


def _domain_valid(V, U):
    return True


_PATH = nodes.monotone_path(exp_coefficient_bounds, _slope, _domain_valid)


def _stationary_valid(p, native, real):
    # Preserve the finite-normal domain of the previous exp transfer, including
    # overflow along its auxiliary linear path when the admitted range is clipped.
    # The checked coefficients are used only for the validity mask.
    return jnp.all(nodes.finite(nodes.path(_PATH, None, p, native, real)), axis=0)


def _levels(c, g, a, lo, hi):
    # L(y) = -6a since f'''/f'' = 1.
    level = c - 1.5 - 0.25 * g * (g / jnp.where(a != 0, a, 1))
    return jnp.where((a != 0) & (lo <= level) & (level <= hi), level, jnp.nan)[None]


def _jets(y):
    value = jnp.exp(y)
    return value, value


def _slope_change(c, y):
    return -jnp.exp(jnp.maximum(c, y)) * jnp.expm1(-jnp.abs(y - c)) * jnp.sign(y - c)


def _stationary():
    return StationaryHooks(
        _levels,
        _jets,
        lambda c, d: jnp.abs(d) <= 0.125,
        _slope_change,
        lambda c: exp_linear_ratio_bounds(c, c),
        valid=_stationary_valid,
    )


IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jnp.exp),
        path=_PATH,
        stationary=_stationary,
    ),
    value_range=value_range,
)

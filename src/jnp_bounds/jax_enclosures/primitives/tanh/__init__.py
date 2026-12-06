"""Stable scalar tanh enclosures for JAX."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, curvature_levels
from jnp_bounds.jax_enclosures.primitives._scalar import endpoint_image, native_coefficients
from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import (
    SPECS,
    _center_terms,
    _tanh_ratio,
    tanh_derivative_range,
    tanh_linear_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation


def _jets(y):
    t, s, _ = _center_terms(-jnp.abs(y))
    t = jnp.copysign(t, y)
    return -2 * s * t, 2 * s * (3 * t**2 - 1)


def _slope_change(c, y):
    _, s, _ = _center_terms(-jnp.abs(c))
    _, v, _ = _center_terms(-jnp.abs(y))
    return v - s


def _log_curvature(y):
    t = jnp.tanh(y)
    return 1 / t - 3 * t


def _fourth_bound(lo, hi):
    # f'''' = 8*tanh(y)*sech²(y)*(2-3*tanh²(y)).
    return 16 * tanh_derivative_range(lo, hi).upper


def _stationary():
    return StationaryHooks(
        curvature_levels(_log_curvature, (0.0,)),
        _jets,
        lambda c, d: jnp.abs(d) <= 0.125,
        _slope_change,
        lambda c: tanh_linear_ratio_bounds(c, c),
        ratio=lambda c, y, d: _tanh_ratio(c, y, 2, displacement=d),
        fourth_bound=_fourth_bound,
    )


IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jnp.tanh),
        path=derivative_path(tanh_derivative_range),
        stationary=_stationary,
    ),
    value_range=partial(endpoint_image, jnp.tanh),
)

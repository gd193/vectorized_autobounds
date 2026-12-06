"""Stable scalar sigmoid enclosures for JAX, via tanh at halved arguments."""

from functools import partial

import jax
import jax.numpy as jnp

from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, curvature_levels
from jnp_bounds.jax_enclosures.primitives._scalar import endpoint_image, native_coefficients
from jnp_bounds.jax_enclosures.primitives.sigmoid.enclosures import (
    SPECS,
    _sigmoid_from_tanh,
    sigmoid_derivative_range,
    sigmoid_linear_ratio_bounds,
)
from jnp_bounds.jax_enclosures.primitives.tanh import (
    _fourth_bound,
    _jets,
    _log_curvature,
    _slope_change,
)
from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import _tanh_ratio
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation


def _sigmoid_jets(y):
    second, third = _jets(y / 2)
    return second / 8, third / 16


def _stationary():
    return StationaryHooks(
        curvature_levels(lambda y: _log_curvature(y / 2) / 2, (0.0,)),
        _sigmoid_jets,
        lambda c, d: jnp.abs(d) <= 0.25,
        lambda c, y: _slope_change(c / 2, y / 2) / 4,
        lambda c: sigmoid_linear_ratio_bounds(c, c),
        ratio=lambda c, y, d: _sigmoid_from_tanh(
            _tanh_ratio(c / 2, y / 2, 2, displacement=d / 2), c.dtype
        ),
        fourth_bound=lambda lo, hi: _fourth_bound(lo / 2, hi / 2) / 32,
    )


IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.sigmoid),
        path=derivative_path(sigmoid_derivative_range),
        stationary=_stationary,
    ),
    value_range=partial(endpoint_image, jax.nn.sigmoid),
)

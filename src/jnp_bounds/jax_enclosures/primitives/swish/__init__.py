"""Stable scalar swish (SiLU) enclosures for JAX, via sigmoid remainder ratios."""

from functools import partial

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, curvature_levels
from jnp_bounds.jax_enclosures.primitives._scalar import (
    image_with_minimum,
    native_coefficients,
    reflected_slope_change,
)
from jnp_bounds.jax_enclosures.primitives.swish.enclosures import (
    SPECS,
    _sigmoid_bounds,
    swish_derivative_range,
    swish_linear_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation
from jnp_bounds.primitive_constants.swish import _SWISH_A, _SWISH_MINIMUM


def _tail(y):
    e = jnp.exp(-jnp.abs(y))
    return e / (1 + e)


def _jets(y):
    s = _tail(y)
    rate = s * (1 - s)
    t = jnp.tanh(y / 2)
    return rate * (2 - y * t), rate * (y * (1.5 * t * t - 0.5) - 3 * t)


def _slope_change(c, y):
    def reflected(x):
        s = _tail(x)
        return s - jnp.abs(x) * (s * (1 - s))

    return reflected_slope_change(reflected, c, y)


def _log_curvature(y):
    # H=2-y*tanh(y/2), f''=sigmoid'(y)*H. Since H''=-t'*H for
    # t=tanh(y/2), the log-curvature derivative is -2*t'-(H'/H)^2.
    t = jnp.tanh(y / 2)
    tp = 0.5 * (1 - t * t)
    return -t - (t + y * tp) / (2 - y * t)


def _stationary():
    return StationaryHooks(
        curvature_levels(_log_curvature, (-_SWISH_A, _SWISH_A)),
        _jets,
        lambda c, d: jnp.abs(d) <= 0.125,
        _slope_change,
        lambda c: swish_linear_ratio_bounds(c, c),
        turns=(_SWISH_MINIMUM,),
    )


def _value_range(region):
    return image_with_minimum(
        lambda y: ia.multiply(_sigmoid_bounds(y, y), y), region, _SWISH_MINIMUM
    )


IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, jax.nn.silu),
        path=derivative_path(swish_derivative_range, gate_derivative_upper=0.25),
        stationary=_stationary,
    ),
    value_range=_value_range,
)

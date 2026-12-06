"""Stable scalar exact-GELU enclosures for JAX, via Gaussian-CDF remainder ratios."""

from functools import partial

import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.composition.nodes import derivative_path
from jnp_bounds.jax_enclosures.composition.sharp_scalar import StationaryHooks, curvature_levels
from jnp_bounds.jax_enclosures.primitives._scalar import (
    image_with_minimum,
    native_coefficients,
    reflected_slope_change,
)
from jnp_bounds.jax_enclosures.primitives.gelu.enclosures import (
    _INV_SQRT_2PI,
    SPECS,
    _cdf,
    _native,
    _tail,
    gelu_derivative_range,
    gelu_linear_ratio_bounds,
)
from jnp_bounds.jax_enclosures.protocols import CompositionHooks, JaxImplementation
from jnp_bounds.primitive_constants.gelu import (
    _GELU_A,
    _GELU_CLAMP,
    _GELU_HESSIAN_PEAK,
    _GELU_MINIMUM,
)
from jnp_bounds.types import Interval


def _jets(y):
    # Beyond the clamp, the density and derivatives round to zero.
    x = jnp.clip(y, -_GELU_CLAMP, _GELU_CLAMP)
    x2 = x * x
    density = jnp.exp(-x2 / 2) * _INV_SQRT_2PI
    return (2 - x2) * density, x * (x2 - 4) * density


def _slope_change(c, y):
    def reflected(x):
        a = jnp.minimum(jnp.abs(x), _GELU_CLAMP)
        tail, _ = _tail(x)
        return tail - a * jnp.exp(-a * a / 2) * _INV_SQRT_2PI

    return reflected_slope_change(reflected, c, y)


def _stationary():
    # r = -y - 2y/(2-y²), with r' < 0 on each curvature interval.
    return StationaryHooks(
        curvature_levels(lambda y: -y - 2 * y / (2 - y * y), (-_GELU_A, _GELU_A)),
        _jets,
        lambda c, d: jnp.abs(d) * jnp.maximum(1, jnp.abs(c)) <= 0.125,
        _slope_change,
        lambda c: gelu_linear_ratio_bounds(c, c),
        turns=(_GELU_MINIMUM,),
    )


def _value_range(region):
    def bounds(y):
        value, error = _cdf(y)
        return ia.multiply(Interval(value - error, value + error), y)

    return image_with_minimum(bounds, region, _GELU_MINIMUM)


# The stored density maximum rounds above 1/sqrt(2*pi) in f32/f64.
IMPLEMENTATION = JaxImplementation(
    enclosures=SPECS,
    hooks=CompositionHooks(
        partial(native_coefficients, _native),
        path=derivative_path(gelu_derivative_range, gate_derivative_upper=_GELU_HESSIAN_PEAK),
        stationary=_stationary,
    ),
    value_range=_value_range,
)

"""Scalar sigmoid enclosures with fixed coefficients below the final degree.

sigmoid(x) = (1 + tanh(x/2))/2, so every sigmoid bound is the tanh bound at
(x0/2, x/2) divided by 2**(degree + 1); see _sigmoid_from_tanh.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.jax_enclosures.primitives.tanh.enclosures import (
    _tanh_ratio,
    tanh_coefficient_bounds,
    tanh_cubic_coefficient_bounds,
    tanh_derivative_range,
    tanh_linear_coefficient_bounds,
    tanh_ratio_bounds,
)
from jnp_bounds.types import ElementwiseTaylorEnclosure, Interval, IntervalRep, jax_NDArray


def _sigmoid_from_tanh(bounds: Interval, dtype, degree: int = 2) -> Interval:
    """Scale a tanh ratio interval at (x0/2, x/2) to the sigmoid ratio.

    sigmoid(x) = (1 + tanh(x/2))/2 gives
    R_sigmoid(x0, x) = R_tanh(x0/2, x/2) / 2**(degree + 1).
    Halving and dividing by powers of two are exact for normal results; one
    smallest-normal unit outward covers the inward rounding a subnormal
    quotient may take.
    """
    tiny = jnp.finfo(dtype).tiny
    factor = 2 ** (degree + 1)
    return Interval(bounds.lower / factor - tiny, bounds.upper / factor + tiny)


def sigmoid_linear_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-1 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(_tanh_ratio(x0 / 2, x / 2, 1), x0.dtype, 1)


def sigmoid_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-2 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(tanh_ratio_bounds(x0 / 2, x / 2), x0.dtype)


def sigmoid_cubic_ratio_bounds(x0: jax_NDArray, x: jax_NDArray) -> Interval:
    """Return an outward bound for the degree-3 sigmoid remainder ratio."""
    return _sigmoid_from_tanh(_tanh_ratio(x0 / 2, x / 2, 3), x0.dtype, 3)


def sigmoid_linear_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """tanh_linear_coefficient_bounds at halved arguments: turning point 0."""
    bounds = tanh_linear_coefficient_bounds(x0 / 2, lower / 2, upper / 2)
    return _sigmoid_from_tanh(bounds, x0.dtype, 1)


def sigmoid_coefficient_bounds(x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray) -> Interval:
    """tanh_coefficient_bounds at halved arguments: turning points +/- acosh(2)."""
    return _sigmoid_from_tanh(tanh_coefficient_bounds(x0 / 2, lower / 2, upper / 2), x0.dtype)


def sigmoid_cubic_coefficient_bounds(
    x0: jax_NDArray, lower: jax_NDArray, upper: jax_NDArray
) -> Interval:
    """tanh_cubic_coefficient_bounds at halved arguments: turning points 0, +/- 2*beta."""
    bounds = tanh_cubic_coefficient_bounds(x0 / 2, lower / 2, upper / 2)
    return _sigmoid_from_tanh(bounds, x0.dtype, 3)


def sigmoid_derivative_range(lower, upper):
    """sigmoid'(x)=tanh'(x/2)/4, retaining the existing scaling guard."""
    bounds = _sigmoid_from_tanh(tanh_derivative_range(lower / 2, upper / 2), lower.dtype, degree=1)
    return Interval(jnp.maximum(bounds.lower, 0), jnp.minimum(bounds.upper, 0.25))


_validate = functools.partial(_scalar.validate, "sigmoid")
_assemble = functools.partial(_scalar.assemble, jax.nn.sigmoid)


def degree2(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = sigmoid_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 2, bounds.lower, bounds.upper)


def degree1(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = sigmoid_linear_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 1, bounds.lower, bounds.upper)


def degree3(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = sigmoid_cubic_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 3, bounds.lower, bounds.upper)

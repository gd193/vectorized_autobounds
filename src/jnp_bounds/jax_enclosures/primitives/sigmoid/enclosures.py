"""Scalar sigmoid enclosures with fixed coefficients below the final degree."""

import functools

import jax

from jnp_bounds._tanh_enclosures import (
    sigmoid_coefficient_bounds,
    sigmoid_cubic_coefficient_bounds,
    sigmoid_linear_coefficient_bounds,
)
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.types import ElementwiseTaylorEnclosure, IntervalRep, jax_NDArray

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

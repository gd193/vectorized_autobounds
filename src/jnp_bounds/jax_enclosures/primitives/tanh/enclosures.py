"""Scalar tanh enclosures with fixed coefficients below the final degree."""

import functools

import jax.numpy as jnp

from jnp_bounds._tanh_enclosures import (
    tanh_coefficient_bounds,
    tanh_cubic_coefficient_bounds,
    tanh_linear_coefficient_bounds,
)
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.types import ElementwiseTaylorEnclosure, IntervalRep, jax_NDArray

_validate = functools.partial(_scalar.validate, "tanh")
_assemble = functools.partial(_scalar.assemble, jnp.tanh)


def degree2(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = tanh_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 2, bounds.lower, bounds.upper)


def degree1(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = tanh_linear_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 1, bounds.lower, bounds.upper)


def degree3(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = tanh_cubic_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 3, bounds.lower, bounds.upper)

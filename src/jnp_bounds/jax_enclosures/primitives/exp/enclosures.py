"""Scalar exp enclosures with fixed coefficients below the final degree."""

import functools

import jax.numpy as jnp

from jnp_bounds._exp_enclosures import exp_coefficient_bounds
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.types import ElementwiseTaylorEnclosure, IntervalRep, jax_NDArray

_validate = functools.partial(_scalar.validate, "exp")
_assemble = functools.partial(_scalar.assemble, jnp.exp)


def _enclosure(degree: int, center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = exp_coefficient_bounds(center, lower, upper, degree)
    return _assemble(center, region, degree, bounds.lower, bounds.upper)


degree1 = functools.partial(_enclosure, 1)
degree2 = functools.partial(_enclosure, 2)
degree3 = functools.partial(_enclosure, 3)

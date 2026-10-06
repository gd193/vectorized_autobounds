"""Scalar Softplus enclosures with fixed coefficients below the final degree.

The stable ratio routines remain in ``_softplus_enclosures`` while their
numerical implementation is shared with existing composition algorithms.
Fixed coefficients are native JAX JVPs: the second is (1 - p1) * p1 for
p1 = exp(x - softplus(x)), which loses accuracy and flushes to zero for large
positive x.
"""

import functools

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds._softplus_enclosures import (
    softplus_cubic_coefficient_bounds,
    softplus_linear_ratio_bounds,
    softplus_ratio_bounds,
)
from jnp_bounds.jax_enclosures.primitives import _scalar
from jnp_bounds.types import (
    ElementwiseTaylorEnclosure,
    IntervalRep,
    MixedIntervalPolynomial,
    jax_NDArray,
)

_validate = functools.partial(_scalar.validate, "Softplus")
_assemble = functools.partial(_scalar.assemble, jax.nn.softplus)


def degree1(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    left = softplus_linear_ratio_bounds(center, lower)
    right = softplus_linear_ratio_bounds(center, upper)
    return _assemble(center, region, 1, left.lower, right.upper)


def degree2(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    middle = jnp.clip(-center, lower, upper)
    left = softplus_ratio_bounds(center, lower)
    right = softplus_ratio_bounds(center, upper)
    peak = softplus_ratio_bounds(center, middle)
    return _assemble(center, region, 2, jnp.minimum(left.lower, right.lower), peak.upper)


def degree3(center: jax_NDArray, region: IntervalRep) -> ElementwiseTaylorEnclosure:
    lower, upper = _validate(center, region)
    bounds = softplus_cubic_coefficient_bounds(center, lower, upper)
    return _assemble(center, region, 3, bounds.lower, bounds.upper)


def degree0(center, region):
    """Range enclosure retained for the degree-zero public scalar request."""
    lower, upper = _validate(center, region)
    return MixedIntervalPolynomial.create(
        jnp.zeros((0, *center.shape), dtype=center.dtype),
        ia.from_endpoints(
            jnp.expand_dims(jnp.broadcast_to(jax.nn.softplus(lower), center.shape), 0),
            jnp.expand_dims(jnp.broadcast_to(jax.nn.softplus(upper), center.shape), 0),
            like=region,
        ),
        dim=1,
    )

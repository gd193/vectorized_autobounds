"""Scalar Softplus enclosures with fixed coefficients below the final degree.

The stable ratio routines remain in ``_softplus_enclosures`` while their
numerical implementation is shared with existing composition algorithms.
"""

import math

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds._softplus_enclosures import (
    softplus_cubic_coefficient_bounds,
    softplus_linear_ratio_bounds,
    softplus_ratio_bounds,
)
from jnp_bounds.types import (
    ElementwiseTaylorEnclosure,
    IntervalRep,
    MixedIntervalPolynomial,
    jax_NDArray,
)


def _coefficients(center: jax_NDArray, degree: int) -> jax_NDArray:
    """Native JAX Taylor coefficients: softplus and its repeated forward JVPs.

    The enclosed function is JAX's softplus, so fixed coefficients follow its AD
    rule even where an algebraically equal form rounds better. The second JVP is
    (1 - p1) * p1 for p1 = exp(x - softplus(x)), which loses accuracy and flushes
    to zero for large positive x; the remainder bounds remain mathematical.
    """

    def jvp(f):
        return lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),))[1]

    derivative, values = jax.nn.softplus, []
    for order in range(degree):
        values.append(derivative(center) / math.factorial(order))
        derivative = jvp(derivative)
    return jnp.stack(values) if values else jnp.zeros((0, *center.shape), center.dtype)


def _validate(center: jax_NDArray, region: IntervalRep) -> tuple[jax_NDArray, jax_NDArray]:
    if center.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError(f"Softplus center needs float32 or float64, got {center.dtype}")
    ia.validate(region)
    lower, upper = ia.endpoints(region)
    if lower.dtype != center.dtype or upper.dtype != center.dtype:
        raise TypeError("Softplus center and region must share a dtype")
    if lower.shape not in ((), center.shape) or upper.shape not in ((), center.shape):
        raise ValueError("Softplus region endpoints must be scalar or match the center shape")
    if center.ndim > 1 or (center.ndim == 1 and center.shape[0] != 1):
        raise ValueError("Scalar Softplus enclosure expects a scalar or singleton center")
    return lower, upper


def _assemble(
    center: jax_NDArray,
    region: IntervalRep,
    degree: int,
    lower: jax_NDArray,
    upper: jax_NDArray,
) -> ElementwiseTaylorEnclosure:
    coeffs = _coefficients(center, degree)
    if lower.ndim < coeffs.ndim:
        lower, upper = jnp.expand_dims(lower, 0), jnp.expand_dims(upper, 0)
    return MixedIntervalPolynomial.create(
        real_coeffs=coeffs,
        interval_coeffs=ia.from_endpoints(lower, upper, like=region),
        dim=1,
    )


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

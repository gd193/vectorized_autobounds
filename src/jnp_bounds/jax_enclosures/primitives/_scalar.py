"""Shared scalar-enclosure plumbing: native coefficients, validation, assembly."""

import math
from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp

from jnp_bounds import interval_arithmetic as ia
from jnp_bounds.jax_enclosures.primitives._numerics import _contains
from jnp_bounds.jax_enclosures.protocols import JaxEnclosureSpec
from jnp_bounds.types import (
    ElementwiseTaylorEnclosure,
    Interval,
    IntervalRep,
    MixedIntervalPolynomial,
    jax_NDArray,
)


def endpoint_image(function, region):
    """Outward endpoint evaluation of a monotone activation."""
    lo, hi = function(region.lower), function(region.upper)
    return Interval(jnp.nextafter(lo, -jnp.inf), jnp.nextafter(hi, jnp.inf))


def image_with_minimum(bounds, region, minimum):
    """Image of an activation decreasing to its sole minimum then increasing."""
    lo, hi = region.lower, region.upper
    left, right = bounds(lo), bounds(hi)
    lower = jnp.minimum(left.lower, right.lower)
    at_minimum = bounds(jnp.full_like(lo, minimum)).lower
    return Interval(
        jnp.where(_contains(lo, hi, minimum), jnp.minimum(lower, at_minimum), lower),
        jnp.maximum(left.upper, right.upper),
    )


def reflected_slope_change(slope_on_negative, c, y):
    """Difference of slopes with f'(x) = 1 - f'(-x), including both tails."""
    left = slope_on_negative(-jnp.abs(c))
    right = slope_on_negative(-jnp.abs(y))
    return jnp.where(
        c >= 0,
        jnp.where(y >= 0, left - right, (left + right) - 1),
        jnp.where(y >= 0, 1 - (left + right), right - left),
    )


def native_coefficients(
    function: Callable[[jax_NDArray], jax_NDArray], center: jax_NDArray, degree: int
) -> jax_NDArray:
    """Native JAX Taylor coefficients: the function and its repeated forward JVPs.

    The enclosed function is the JAX implementation, so fixed coefficients follow
    its AD rule even where an algebraically equal form rounds better. Remainder
    bounds stay mathematical.
    """

    def jvp(f):
        return lambda x: jax.jvp(f, (x,), (jnp.ones_like(x),))[1]

    derivative, values = function, []
    for order in range(degree):
        values.append(derivative(center) / math.factorial(order))
        derivative = jvp(derivative)
    return jnp.stack(values) if values else jnp.zeros((0, *center.shape), center.dtype)


def validate(
    name: str, center: jax_NDArray, region: IntervalRep
) -> tuple[jax_NDArray, jax_NDArray]:
    if center.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError(f"{name} center needs float32 or float64, got {center.dtype}")
    ia.validate(region)
    lower, upper = ia.endpoints(region)
    if lower.dtype != center.dtype or upper.dtype != center.dtype:
        raise TypeError(f"{name} center and region must share a dtype")
    if lower.shape not in ((), center.shape) or upper.shape not in ((), center.shape):
        raise ValueError(f"{name} region endpoints must be scalar or match the center shape")
    if center.ndim > 1 or (center.ndim == 1 and center.shape[0] != 1):
        raise ValueError(f"Scalar {name} enclosure expects a scalar or singleton center")
    return lower, upper


def assemble(
    function: Callable[[jax_NDArray], jax_NDArray],
    center: jax_NDArray,
    region: IntervalRep,
    degree: int,
    lower: jax_NDArray,
    upper: jax_NDArray,
) -> ElementwiseTaylorEnclosure:
    coeffs = native_coefficients(function, center, degree)
    if lower.ndim < coeffs.ndim:
        lower, upper = jnp.expand_dims(lower, 0), jnp.expand_dims(upper, 0)
    return MixedIntervalPolynomial(
        real_coeffs=coeffs,
        interval_coeffs=ia.from_endpoints(lower, upper, like=region),
        dim=1,
    )


def _enclosure(name, function, degree, coefficient_bounds, center, region):
    lower, upper = validate(name, center, region)
    bounds = coefficient_bounds(center, lower, upper)
    return assemble(function, center, region, degree, bounds.lower, bounds.upper)


def specs(name, function, rules) -> tuple[JaxEnclosureSpec, ...]:
    """Bind (degree, coefficient bounds, ratio) rows once during primitive setup."""
    return tuple(
        JaxEnclosureSpec(
            degree,
            partial(_enclosure, name, function, degree, coefficient_bounds),
            ratio=ratio,
        )
        for degree, coefficient_bounds, ratio in rules
    )
